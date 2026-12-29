// =============================================================================
//  relate_nonlinear.cpp — models without a closed-form solution
//  (NONLINREG, PIECEWISE, QUANTILEREG)
// =============================================================================

#include "relate_fit.hpp"
#include "st/math/optimize.hpp"

#include <memory>

namespace st::proc::relate {

using namespace st::engine;
using namespace st::math;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// ---- Nonlinear least squares ---------------------------------------------------
//
// Every built-in family keeps its form when X is shifted and scaled and Y is scaled. The fit is
// therefore done in u = (X - center) / scale and v = Y / size, where starting values can be
// searched on a fixed grid, and the parameters are mapped back exactly.

struct NonlinearModel {
    std::string id;
    std::string formula;
    std::vector<std::string> names;
    // Value at one point and derivatives with respect to the parameters q.
    std::function<double(const Eigen::VectorXd& q, double u, Eigen::VectorXd& grad)> eval;
    // Transformation of X before fitting.
    enum class Scaling { ShiftAndScale, ScaleOnly, Log } scaling{Scaling::ShiftAndScale};
    // Original parameters from q, given center c and scale s of X and the size of Y, and the
    // inverse map.
    std::function<Eigen::VectorXd(const Eigen::VectorXd& q, double c, double s, double size)> to_original;
    std::function<Eigen::VectorXd(const Eigen::VectorXd& p, double c, double s, double size)> from_original;
    // Starting grid of the parameters that enter nonlinearly; the others are solved for.
    std::vector<std::vector<double>> grid;
    std::vector<int> nonlinear;  // positions of the grid parameters in q
    std::vector<int> additive;   // parameters of order 1 for which 0 is an ordinary value
};

std::vector<double> signed_rates(std::initializer_list<double> values) {
    std::vector<double> out;
    for (double v : values) {
        out.push_back(v);
        out.push_back(-v);
    }
    return out;
}

std::vector<NonlinearModel> nonlinear_models() {
    using V = Eigen::VectorXd;
    using Scaling = NonlinearModel::Scaling;
    const auto rates = signed_rates({0.03, 0.1, 0.3, 0.7, 1.5, 3.0, 6.0, 12.0, 30.0});
    std::vector<double> positions;
    for (int i = -8; i <= 8; ++i) positions.push_back(0.25 * i);

    std::vector<NonlinearModel> m;
    m.push_back({"exponential", "Y = a * exp(b * X)", {"a (Scale)", "b (Rate)"},
                 [](const V& q, double u, V& g) {
                     const double e = std::exp(q(1) * u);
                     g(0) = e;
                     g(1) = q(0) * u * e;
                     return q(0) * e;
                 },
                 Scaling::ShiftAndScale,
                 [](const V& q, double c, double s, double size) {
                     return V{{size * q(0) * std::exp(-q(1) * c / s), q(1) / s}};
                 },
                 [](const V& p, double c, double s, double size) {
                     return V{{p(0) / size * std::exp(p(1) * c), p(1) * s}};
                 },
                 {rates}, {1}, {1}});
    m.push_back({"logistic", "Y = L / (1 + exp(-k*(X - x0)))", {"L (Asymptote)", "k (Growth Rate)", "x0 (Midpoint)"},
                 [](const V& q, double u, V& g) {
                     const double f = sigmoid(q(1) * (u - q(2)));
                     const double slope = q(0) * f * sigmoid(-q(1) * (u - q(2)));
                     g(0) = f;
                     g(1) = slope * (u - q(2));
                     g(2) = -slope * q(1);
                     return q(0) * f;
                 },
                 Scaling::ShiftAndScale,
                 [](const V& q, double c, double s, double size) {
                     return V{{size * q(0), q(1) / s, c + s * q(2)}};
                 },
                 [](const V& p, double c, double s, double size) {
                     return V{{p(0) / size, p(1) * s, (p(2) - c) / s}};
                 },
                 {signed_rates({0.5, 1.0, 2.0, 4.0, 8.0, 16.0}), positions}, {1, 2}, {1, 2}});
    m.push_back({"michaelis_menten", "Y = Vmax * X / (Km + X)", {"Vmax", "Km"},
                 [](const V& q, double u, V& g) {
                     const double d = q(1) + u;
                     g(0) = u / d;
                     g(1) = -q(0) * u / (d * d);
                     return q(0) * u / d;
                 },
                 Scaling::ScaleOnly,
                 [](const V& q, double, double s, double size) { return V{{size * q(0), s * q(1)}}; },
                 [](const V& p, double, double s, double size) { return V{{p(0) / size, p(1) / s}}; },
                 {{0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0}}, {1}, {}});
    m.push_back({"gompertz", "Y = a * exp(-b * exp(-c * X))", {"a (Asymptote)", "b (Displacement)", "c (Rate)"},
                 [](const V& q, double u, V& g) {
                     const double inner = std::exp(-q(2) * u);
                     const double outer = std::exp(-q(1) * inner);
                     g(0) = outer;
                     g(1) = -q(0) * outer * inner;
                     g(2) = q(0) * outer * q(1) * inner * u;
                     if (outer == 0.0) g.tail(2).setZero();
                     return q(0) * outer;
                 },
                 Scaling::ShiftAndScale,
                 [](const V& q, double c, double s, double size) {
                     return V{{size * q(0), q(1) * std::exp(q(2) * c / s), q(2) / s}};
                 },
                 [](const V& p, double c, double s, double size) {
                     return V{{p(0) / size, p(1) * std::exp(-p(2) * c), p(2) * s}};
                 },
                 {signed_rates({0.05, 0.2, 0.7, 2.0, 6.0}), signed_rates({0.3, 1.0, 2.0, 4.0, 8.0})}, {1, 2}, {2}});
    m.push_back({"power", "Y = a * X^b", {"a (Scale)", "b (Exponent)"},
                 [](const V& q, double u, V& g) {
                     if (std::isinf(u)) {  // X = 0: Y = 0 for a positive exponent
                         g.setZero();
                         return q(1) > 0.0 ? 0.0 : kNaN;
                     }
                     const double e = std::exp(q(1) * u);
                     g(0) = e;
                     g(1) = q(0) * u * e;
                     return q(0) * e;
                 },
                 Scaling::Log,
                 [](const V& q, double c, double s, double size) {
                     return V{{size * q(0) * std::exp(-q(1) * c / s), q(1) / s}};
                 },
                 [](const V& p, double c, double s, double size) {
                     return V{{p(0) / size * std::exp(p(1) * c), p(1) * s}};
                 },
                 {rates}, {1}, {1}});
    m.push_back({"asymptotic", "Y = a - b * exp(-c * X)", {"a (Asymptote)", "b (Range)", "c (Rate)"},
                 [](const V& q, double u, V& g) {
                     const double e = std::exp(-q(2) * u);
                     g(0) = 1.0;
                     g(1) = -e;
                     g(2) = q(1) * u * e;
                     return q(0) - q(1) * e;
                 },
                 Scaling::ShiftAndScale,
                 [](const V& q, double c, double s, double size) {
                     return V{{size * q(0), size * q(1) * std::exp(q(2) * c / s), q(2) / s}};
                 },
                 [](const V& p, double c, double s, double size) {
                     return V{{p(0) / size, p(1) / size * std::exp(-p(2) * c), p(2) * s}};
                 },
                 {rates}, {2}, {0, 2}});
    return m;
}

struct NonlinearFit {
    Eigen::VectorXd params;
    Eigen::MatrixXd unscaled_cov;  // (J'J)^-1 in original parameters; NaN when not identified
    Eigen::VectorXd fitted;
    std::function<Eigen::VectorXd(const Eigen::VectorXd& x)> predict;
    int iterations{0};
    bool converged{false};
    bool identified{false};
    bool better_minimum{false};  // the automatic search found a clearly lower SSE than the user's start
};

OptimizeResult least_squares(const NonlinearModel& m, const Eigen::VectorXd& u, const Eigen::VectorXd& v,
                             const Eigen::VectorXd& start, const st::core::JobContext& job) {
    // The optimizer differentiates with steps relative to each parameter, which fails for values
    // next to 0. Parameters that may be 0 are therefore passed with an offset.
    Eigen::VectorXd offset = Eigen::VectorXd::Zero(start.size());
    for (int j : m.additive) offset(j) = 10.37;
    const auto residuals = [&](const Eigen::VectorXd& z) {
        job.throw_if_cancelled();
        const Eigen::VectorXd q = z - offset;
        Eigen::VectorXd grad(q.size());
        Eigen::VectorXd r(v.size());
        for (Eigen::Index i = 0; i < v.size(); ++i) r(i) = m.eval(q, u(i), grad) - v(i);
        return r;
    };
    OptimizeResult result = levenberg_marquardt(residuals, start + offset, 1e-13, 1000);
    for (int j : m.additive) result.x[static_cast<size_t>(j)] -= offset(j);
    return result;
}

// Starting points: for each grid value of the nonlinear parameters the linear ones follow by
// least squares. Returns the best few.
std::vector<Eigen::VectorXd> starting_points(const NonlinearModel& m, const Eigen::VectorXd& u,
                                             const Eigen::VectorXd& v, size_t count) {
    const Eigen::Index n = v.size();
    const Eigen::Index k = static_cast<Eigen::Index>(m.names.size());
    std::vector<Eigen::Index> linear;
    for (Eigen::Index j = 0; j < k; ++j) {
        if (std::find(m.nonlinear.begin(), m.nonlinear.end(), static_cast<int>(j)) == m.nonlinear.end()) {
            linear.push_back(j);
        }
    }
    std::vector<std::pair<double, Eigen::VectorXd>> found;
    std::vector<size_t> at(m.grid.size(), 0);
    Eigen::VectorXd grad(k);
    for (bool more = true; more;) {
        Eigen::VectorXd q = Eigen::VectorXd::Zero(k);
        for (size_t a = 0; a < at.size(); ++a) q(m.nonlinear[a]) = m.grid[a][at[a]];
        // The derivative with respect to a linear parameter is its column of the design.
        Eigen::MatrixXd X(n, static_cast<Eigen::Index>(linear.size()));
        bool usable = true;
        for (Eigen::Index i = 0; i < n && usable; ++i) {
            usable = std::isfinite(m.eval(q, u(i), grad));
            for (size_t l = 0; l < linear.size(); ++l) X(i, static_cast<Eigen::Index>(l)) = grad(linear[l]);
        }
        if (usable && X.allFinite()) {
            const Eigen::VectorXd b = X.colPivHouseholderQr().solve(v);
            for (size_t l = 0; l < linear.size(); ++l) q(linear[l]) = b(static_cast<Eigen::Index>(l));
            const double sse = (v - X * b).squaredNorm();
            if (std::isfinite(sse)) found.emplace_back(sse, q);
        }
        more = false;
        for (size_t a = 0; a < at.size() && !more; ++a) {
            more = ++at[a] < m.grid[a].size();
            if (!more) at[a] = 0;
        }
    }
    std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<Eigen::VectorXd> out;
    for (size_t i = 0; i < found.size() && i < count; ++i) out.push_back(found[i].second);
    return out;
}

NonlinearFit fit_nonlinear(const NonlinearModel& m, const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                           const std::vector<std::optional<double>>& guess, const st::core::JobContext& job) {
    const Eigen::Index n = y.size();
    const Eigen::Index k = static_cast<Eigen::Index>(m.names.size());
    const bool logs = m.scaling == NonlinearModel::Scaling::Log;
    const Eigen::VectorXd base = logs ? Eigen::VectorXd(x.array().log().matrix()) : x;
    double lo = std::numeric_limits<double>::infinity();
    double hi = -lo;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (!std::isfinite(base(i))) continue;  // ln 0
        lo = std::min(lo, base(i));
        hi = std::max(hi, base(i));
    }
    const bool shift = m.scaling != NonlinearModel::Scaling::ScaleOnly;
    const double c = shift ? 0.5 * (lo + hi) : 0.0;
    double s = shift ? 0.5 * (hi - lo) : std::max(std::abs(lo), std::abs(hi));
    if (!(s > 0.0)) s = 1.0;
    const double size = y.cwiseAbs().maxCoeff();
    const Eigen::VectorXd u = ((base.array() - c) / s).matrix();
    const Eigen::VectorXd v = y / size;

    // A stationary point need not be the global minimum, so the best few points of the grid are
    // all tried and the lowest sum of squares wins.
    const auto best_of = [&](const std::vector<Eigen::VectorXd>& from) {
        OptimizeResult best;
        double best_sse = std::numeric_limits<double>::infinity();
        for (const auto& start : from) {
            OptimizeResult trial = least_squares(m, u, v, start, job);
            const Eigen::VectorXd q = vec_to_eigen(trial.x);
            double sse = 0.0;
            Eigen::VectorXd grad(k);
            for (Eigen::Index i = 0; i < n; ++i) sse += std::pow(m.eval(q, u(i), grad) - v(i), 2);
            if (!std::isfinite(sse)) continue;
            // An exact fit is a minimum, although the optimizer cannot tell when a parameter is 0.
            if (trial.rank == k && sse <= 1e-24 * v.squaredNorm()) trial.converged = true;
            const bool tie = std::isfinite(best_sse) && std::abs(sse - best_sse) <= 1e-9 * best_sse;
            if (tie ? (trial.converged && !best.converged) : sse < best_sse) {
                best = std::move(trial);
                best_sse = sse;
            }
        }
        return std::pair{best, best_sse};
    };
    const std::vector<Eigen::VectorXd> starts = starting_points(m, u, v, 6);
    auto [best, best_sse] = best_of(starts);
    bool better_minimum = false;
    if (std::any_of(guess.begin(), guess.begin() + k, [](const auto& g) { return g.has_value(); })) {
        // The user's values replace the automatic ones.
        Eigen::VectorXd p = starts.empty() ? Eigen::VectorXd(Eigen::VectorXd::Ones(k))
                                           : m.to_original(starts.front(), c, s, size);
        for (Eigen::Index j = 0; j < k; ++j) {
            if (guess[static_cast<size_t>(j)]) p(j) = *guess[static_cast<size_t>(j)];
        }
        const auto [own, own_sse] = best_of({m.from_original(p, c, s, size)});
        better_minimum = !std::isfinite(own_sse) || best_sse < (1.0 - 1e-6) * own_sse - 1e-20 * v.squaredNorm();
        best = own;
    }

    NonlinearFit fit;
    const Eigen::VectorXd q = best.x.empty() ? Eigen::VectorXd(Eigen::VectorXd::Constant(k, kNaN)) : vec_to_eigen(best.x);
    fit.better_minimum = better_minimum;
    fit.iterations = best.iterations;
    fit.converged = best.converged;
    fit.params = m.to_original(q, c, s, size);
    fit.predict = [m, q, c, s, size, logs](const Eigen::VectorXd& at) {
        Eigen::VectorXd grad(q.size());
        Eigen::VectorXd out(at.size());
        for (Eigen::Index i = 0; i < at.size(); ++i) {
            out(i) = size * m.eval(q, ((logs ? std::log(at(i)) : at(i)) - c) / s, grad);
        }
        return out;
    };
    fit.fitted = fit.predict(x);

    fit.unscaled_cov = Eigen::MatrixXd::Constant(k, k, kNaN);
    if (best.rank < k || best.cov_unscaled.rows() != k) return fit;  // the data do not determine every parameter

    // Delta method for the exact map to the original parameters.
    Eigen::MatrixXd G(k, k);
    for (Eigen::Index j = 0; j < k; ++j) {
        const double h = 1e-6 * std::max(std::abs(q(j)), 1e-3);
        Eigen::VectorXd up = q;
        Eigen::VectorXd down = q;
        up(j) += h;
        down(j) -= h;
        G.col(j) = (m.to_original(up, c, s, size) - m.to_original(down, c, s, size)) / (up(j) - down(j));
    }
    fit.unscaled_cov = G * best.cov_unscaled * G.transpose() / (size * size);
    fit.identified = fit.unscaled_cov.allFinite();
    return fit;
}

// =============================================================================
// 4. NONLINREG — Nonlinear Least Squares via Levenberg-Marquardt
// =============================================================================
class NonlinregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("NONLINREG", "Nonlinear Regression", "Relate/One Factor/Nonlinear Regression",
                         "Fits nonlinear regression models (exponential, logistic, Michaelis-Menten, Gompertz, power, asymptotic) via Levenberg-Marquardt.",
                         {"nonlinear", "levenberg-marquardt", "curve fitting"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variable", InputKind::NumericColumn, true, "Predictor", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"model", "Nonlinear Model", OptionKind::Enum, "exponential", 0, 0, false,
             {"exponential", "logistic", "michaelis_menten", "gompertz", "power", "asymptotic"}, "Built-in model family"},
            {"p1", "Initial Param 1", OptionKind::Double, nullptr, 0, 0, false, {}, "Override initial guess (empty or 0 = automatic)"},
            {"p2", "Initial Param 2", OptionKind::Double, nullptr, 0, 0, false, {}, "Override initial guess (empty or 0 = automatic)"},
            {"p3", "Initial Param 3", OptionKind::Double, nullptr, 0, 0, false, {}, "Override initial guess (empty or 0 = automatic)"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"parameters", "Parameter Estimates", OutputKind::Table, true, {}},
            {"anova", "ANOVA", OutputKind::Table, true, {}},
            {"fitted_plot", "Fitted Nonlinear Curve", OutputKind::Plot, true, {}},
            {"residual_plot", "Residuals", OutputKind::Plot, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"fitted", "Fitted Values", "NL_FITTED", "Predicted Y"},
            {"residuals", "Residuals", "NL_RESID", "Residuals"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto xy_res = extract_xy(db, req, "Y", {req.input_str("X")}, 4);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const Eigen::VectorXd x = xy.X.col(0);
        const Eigen::VectorXd y = xy.y;
        const Eigen::Index n = y.size();
        const std::string model = to_lower_str(req.option_str("model", "exponential"));
        const double conf = req.option_double("confidence", 95.0);

        const auto models = nonlinear_models();
        const auto found = std::find_if(models.begin(), models.end(), [&](const auto& m) { return m.id == model; });
        if (found == models.end()) return invalid_argument("NONLINREG: unknown model \"" + model + "\".");
        const NonlinearModel& m = *found;
        const std::vector<std::string>& pnames = m.names;
        const std::string& formula = m.formula;
        if (!(x.maxCoeff() > x.minCoeff())) {
            return invalid_argument("NONLINREG: " + xy.x_names[0] + " is constant.");
        }
        if (!(y.maxCoeff() > y.minCoeff())) {
            return invalid_argument("NONLINREG: " + xy.y_name + " is constant, so there is no curve to fit.");
        }
        if (model == "power" && x.minCoeff() < 0.0) {
            return invalid_argument("NONLINREG: the power model needs X >= 0; " + xy.x_names[0] + " has negative values.");
        }

        std::vector<std::optional<double>> guess;
        for (const char* key : {"p1", "p2", "p3"}) {
            auto v = optional_number(req, key);
            if (v && *v == 0.0) v.reset();
            guess.push_back(v);
        }
        const NonlinearFit fit = fit_nonlinear(m, x, y, guess, job);
        if (job.is_cancelled()) return cancelled_error();
        const Eigen::VectorXd& phat = fit.params;
        const Eigen::VectorXd& fitted = fit.fitted;
        const Eigen::VectorXd residuals = y - fitted;
        const double sse = residuals.squaredNorm();
        const double sst = (y.array() - y.mean()).square().sum();
        const double r2 = 1.0 - sse / sst;
        const int np = static_cast<int>(phat.size());
        const int df_err = static_cast<int>(n) - np;
        const double mse = df_err > 0 ? sse / static_cast<double>(df_err) : kNaN;
        const double rmse = std::sqrt(mse);
        const Eigen::MatrixXd cov = mse * fit.unscaled_cov;
        const double tc = t_crit(conf, static_cast<double>(df_err));
        const bool useful = r2 > 1e-10;
        const bool converged = fit.converged && fit.identified && useful;

        TableOutput pt;
        pt.key = "parameters";
        pt.title = "Nonlinear Parameter Estimates (" + formula + ")";
        pt.headers = {"Parameter", "Estimate", "Asymp. SE", "Lower " + fmt_num(conf, 3) + "% CI", "Upper " + fmt_num(conf, 3) + "% CI"};
        for (int j = 0; j < np; ++j) {
            const double se = std::sqrt(cov(j, j));  // NaN when the parameter is not identified
            pt.rows.push_back({pnames[static_cast<size_t>(j)], phat(j), se, phat(j) - tc * se, phat(j) + tc * se});
        }
        pt.summary_text = "Converged: " + std::string(converged ? "Yes" : "No") +
                          " in " + std::to_string(fit.iterations) + " iterations | R² = " +
                          fmt_num(100.0 * r2, 4) + "%";

        TableOutput an;
        an.key = "anova";
        an.title = "Analysis of Variance";
        an.headers = {"Source", "Sum of Squares", "Df", "Mean Square"};
        an.rows.push_back({"Model (corrected)", sst - sse, static_cast<int64_t>(np - 1),
                           (sst - sse) / static_cast<double>(np - 1)});
        an.rows.push_back({"Residual", sse, static_cast<int64_t>(df_err), mse});
        an.rows.push_back({"Total (corrected)", sst, static_cast<int64_t>(n - 1), std::monostate{}});

        ProcedureOutput out;
        out.procedure_id = "NONLINREG";
        out.title = "Nonlinear Regression (" + model + ") — " + xy.y_name;
        out.scalars["r_squared"] = r2;
        out.scalars["rmse"] = rmse;
        out.scalars["sse"] = sse;
        out.scalars["converged"] = converged ? 1.0 : 0.0;
        for (int j = 0; j < np; ++j) {
            out.scalars["param_" + std::to_string(j + 1)] = phat(j);
            out.scalars["se_" + std::to_string(j + 1)] = std::sqrt(cov(j, j));
        }
        if (!phat.allFinite()) {
            out.warnings.push_back("The estimation failed: no parameter values give a finite curve.");
        } else if (!useful) {
            out.warnings.push_back("The fitted curve explains no more than the mean of " + xy.y_name +
                                   "; this model does not suit the data.");
        } else if (!fit.identified) {
            out.warnings.push_back("The data do not determine all parameters: different values give the same curve. "
                                   "Standard errors are not available.");
        } else if (!fit.converged) {
            out.warnings.push_back("The estimation did not converge; do not rely on these estimates.");
        }
        if (fit.better_minimum) {
            out.warnings.push_back("The given starting values lead to a local minimum: automatic starting values give a "
                                   "smaller residual sum of squares. Clear them to get the better fit.");
        }
        out.tables.push_back(std::move(pt));
        out.tables.push_back(std::move(an));

        PlotSpec fp;
        fp.key = "fitted_plot";
        fp.title = "Nonlinear Fit: " + formula;
        fp.kind = PlotKind::Scatter;
        fp.x_label = xy.x_names[0];
        fp.y_label = xy.y_name;
        PlotSeries obs;
        obs.name = "Observed";
        obs.kind = PlotKind::Scatter;
        obs.x = eigen_to_vec(x);
        obs.y = eigen_to_vec(y);
        obs.show_markers = true;
        obs.show_line = false;
        Eigen::VectorXd xg(81);
        for (int g = 0; g <= 80; ++g) {
            xg(g) = x.minCoeff() + (x.maxCoeff() - x.minCoeff()) * static_cast<double>(g) / 80.0;
        }
        PlotSeries crv;
        crv.name = "Fitted";
        crv.kind = PlotKind::Line;
        crv.x = eigen_to_vec(xg);
        crv.y = eigen_to_vec(fit.predict(xg));
        crv.show_line = true;
        crv.show_markers = false;
        fp.series.push_back(std::move(obs));
        fp.series.push_back(std::move(crv));
        out.plots.push_back(std::move(fp));
        out.plots.push_back(residual_scatter_plot("residual_plot", "Residuals vs. Fitted", fitted, residuals, "Fitted"));

        out.saveable_columns.push_back(make_saved_numeric("fitted", "NL_FITTED", xy.max_rows, xy.rows, eigen_to_vec(fitted)));
        out.saveable_columns.push_back(make_saved_numeric("residuals", "NL_RESID", xy.max_rows, xy.rows, eigen_to_vec(residuals)));
        out.analysis_summary = out.title + ": R² = " + fmt_num(100.0 * r2, 4) + "%, RMSE = " + fmt_num(rmse, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

// =============================================================================
// 11. PIECEWISE — Segmented / Piecewise Linear Regression
// =============================================================================
class PiecewiseProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("PIECEWISE", "Piecewise Linear Regression", "Relate/One Factor/Piecewise Linear Regression",
                         "Fits a continuous two-segment linear model with optimal breakpoint (knot) selected by SSE minimization.",
                         {"piecewise", "segmented", "knot", "changepoint"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variable", InputKind::NumericColumn, true, "Predictor", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"knot", "Fixed Knot (empty = estimate)", OptionKind::Double, nullptr, 0, 0, false, {}, "Breakpoint location"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Piecewise Coefficients", OutputKind::Table, true, {}},
            {"summary", "Model Summary", OutputKind::Table, true, {}},
            {"fitted_plot", "Segmented Fit Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        auto xy_res = extract_xy(db, req, "Y", {req.input_str("X")}, 6);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const Eigen::VectorXd x = xy.X.col(0);
        const Eigen::Index n = x.size();

        const double conf = req.option_double("confidence", 95.0);
        std::vector<double> xs = eigen_to_vec(x);
        std::sort(xs.begin(), xs.end());
        const double xmin = xs.front();
        const double xmax = xs.back();
        std::vector<double> distinct = xs;
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        if (distinct.size() < 4) {
            return invalid_argument("PIECEWISE needs at least 4 different values of " + xy.x_names[0] + ", found " +
                                    std::to_string(distinct.size()) + ".");
        }

        const auto design_at = [&](double k) {
            Eigen::MatrixXd X2(n, 2);
            X2.col(0) = x;
            X2.col(1) = (x.array() - k).cwiseMax(0.0).matrix();
            return X2;
        };
        // Residual sum of squares for a knot at xmin + t (xmax - xmin).
        const double span = xmax - xmin;
        const Eigen::VectorXd u = ((x.array() - xmin) / span).matrix();
        const Eigen::VectorXd yc = (xy.y.array() - xy.y.mean()).matrix();
        const auto sse_at = [&](double t) {
            Eigen::MatrixXd X3(n, 3);
            X3.col(0).setOnes();
            X3.col(1) = u;
            X3.col(2) = (u.array() - t).cwiseMax(0.0).matrix();
            return (yc - X3 * X3.colPivHouseholderQr().solve(yc)).squaredNorm();
        };

        double best_knot = 0.0;
        double knot_lo = kNaN;
        double knot_hi = kNaN;
        const auto fixed = optional_number(req, "knot");
        if (fixed) {
            best_knot = *fixed;
            if (!(best_knot > xmin && best_knot < xmax)) {
                return invalid_argument("PIECEWISE: the knot " + fmt_num(best_knot, 6) + " is outside the range of " +
                                        xy.x_names[0] + " (" + fmt_num(xmin, 6) + " to " + fmt_num(xmax, 6) + ").");
            }
        } else {
            // At least two different X values stay on each side. Between two data values the
            // sum of squares is smooth, so each interval is searched on its own when there are
            // few of them, and on a grid otherwise.
            const double a = (distinct[1] - xmin) / span;
            const double b = (distinct[distinct.size() - 2] - xmin) / span;
            std::vector<double> grid;
            const size_t inner = distinct.size() - 2;
            const size_t stride = std::max<size_t>(1, inner / 200);
            for (size_t i = 1; i < distinct.size() - 1; i += stride) grid.push_back((distinct[i] - xmin) / span);
            if (grid.back() < b) grid.push_back(b);
            double best_sse = std::numeric_limits<double>::infinity();
            double best_t = a;
            for (size_t i = 0; i < grid.size(); ++i) {
                if (job.is_cancelled()) return cancelled_error();
                const double s = sse_at(grid[i]);
                if (s < best_sse) { best_sse = s; best_t = grid[i]; }
            }
            std::vector<std::pair<double, size_t>> ranked;
            for (size_t i = 0; i + 1 < grid.size(); ++i) {
                ranked.emplace_back(sse_at(0.5 * (grid[i] + grid[i + 1])), i);
            }
            std::sort(ranked.begin(), ranked.end());
            if (ranked.size() > 12) ranked.resize(12);
            for (const auto& [mid_sse, i] : ranked) {
                (void)mid_sse;
                if (job.is_cancelled()) return cancelled_error();
                const auto opt = minimize_1d(sse_at, grid[i], grid[i + 1], 1e-10, 200);
                if (opt.x.empty()) continue;
                const double s = sse_at(opt.x[0]);
                if (s < best_sse) { best_sse = s; best_t = opt.x[0]; }
            }
            best_knot = xmin + span * best_t;

            // Profile confidence limits: knots whose fit is not significantly worse.
            const double df = static_cast<double>(n - 4);
            const double tq = t_crit(conf, df);
            const double limit = best_sse * (1.0 + tq * tq / df);
            const auto crossing = [&](double end) {
                if (!(sse_at(end) > limit)) return kNaN;  // open on this side
                double inside = best_t;
                double outside = end;
                const int steps = 100;
                for (int i = 1; i <= steps; ++i) {  // outermost knot that is still acceptable
                    const double t = end + (best_t - end) * static_cast<double>(i) / steps;
                    if (sse_at(t) <= limit) { inside = t; break; }
                    outside = t;
                }
                for (int i = 0; i < 60; ++i) {
                    const double mid = 0.5 * (inside + outside);
                    (sse_at(mid) <= limit ? inside : outside) = mid;
                }
                return xmin + span * inside;
            };
            if (n > 4 && best_sse > 0.0) {
                knot_lo = crossing(a);
                knot_hi = crossing(b);
            }
        }

        auto fit_res = fit_lm(design_at(best_knot), xy.y);
        if (!fit_res) return fit_res.error();
        LmFit fit = std::move(fit_res).value();
        auto& ols = fit.ols;
        if (!fixed && ols.sse > 0.0) {
            // An estimated knot is a fourth parameter. Its column of the Jacobian is
            // -(slope change) for X > knot; the standard errors then include its uncertainty.
            Eigen::MatrixXd J(n, 3);
            J.leftCols(2) = design_at(best_knot);
            J.col(2) = (x.array() > best_knot).cast<double>().matrix() * -ols.beta(2);
            const Design jd = make_design(J);
            const Eigen::MatrixXd info = jd.Z.transpose() * jd.Z;
            ols.df_error -= 1;
            const double df = static_cast<double>(ols.df_error);
            ols.mse = df > 0.0 ? ols.sse / df : kNaN;
            ols.rmse = std::sqrt(ols.mse);
            ols.adj_r_squared = 1.0 - (1.0 - ols.r_squared) * static_cast<double>(n - 1) / df;
            ols.aic += 2.0;
            ols.bic += std::log(static_cast<double>(n));
            const Eigen::MatrixXd cov = ols.mse * jd.T * covariance_from_information(info) * jd.T.transpose();
            for (int j = 0; j < 3; ++j) {
                ols.std_error(j) = jd.deficient() || df <= 0.0 ? kNaN : std::sqrt(cov(j, j));
                ols.t_stat(j) = wald_ratio(ols.beta(j), ols.std_error(j));
                ols.p_value(j) = two_sided_t_p(ols.t_stat(j), df);
            }
        }

        ProcedureOutput out;
        out.procedure_id = "PIECEWISE";
        out.title = "Piecewise Linear Regression — " + xy.y_name;
        out.scalars["knot"] = best_knot;
        out.scalars["r_squared"] = ols.r_squared;
        out.scalars["slope_1"] = ols.beta(1);
        out.scalars["slope_2"] = ols.beta(1) + ols.beta(2);
        out.scalars["rmse"] = ols.rmse;

        auto ct = lm_coeff_table(fit, {"Intercept", "Slope (X <= knot)", "Slope Change (X > knot)"}, conf);
        ct.rows.push_back({fixed ? "Knot (fixed)" : "Knot (estimated)", best_knot, std::monostate{}, std::monostate{},
                           std::monostate{}, cell_unless(std::isnan(knot_lo), knot_lo),
                           cell_unless(std::isnan(knot_hi), knot_hi)});
        ct.footnotes.push_back("Second-segment slope = " + fmt_num(ols.beta(1) + ols.beta(2), 5));
        if (!fixed) {
            ct.footnotes.push_back("The knot is counted as an estimated parameter; its limits come from the profile "
                                   "sum of squares. An empty limit means the data do not bound it on that side.");
            if (!std::isnan(knot_lo)) out.scalars["knot_lower"] = knot_lo;
            if (!std::isnan(knot_hi)) out.scalars["knot_upper"] = knot_hi;
        }
        out.tables.push_back(std::move(ct));
        out.tables.push_back(lm_summary_table(fit));

        PlotSpec pl;
        pl.key = "fitted_plot";
        pl.title = out.title;
        pl.kind = PlotKind::Scatter;
        pl.x_label = xy.x_names[0];
        pl.y_label = xy.y_name;
        PlotSeries pts;
        pts.name = "Observed";
        pts.kind = PlotKind::Scatter;
        pts.x = eigen_to_vec(x);
        pts.y = eigen_to_vec(xy.y);
        PlotSeries seg;
        seg.name = "Piecewise Fit";
        seg.kind = PlotKind::Line;
        seg.x = {xmin, best_knot, xmax};
        seg.y = {ols.beta(0) + ols.beta(1) * xmin,
                 ols.beta(0) + ols.beta(1) * best_knot,
                 ols.beta(0) + ols.beta(1) * xmax + ols.beta(2) * std::max(0.0, xmax - best_knot)};
        seg.show_line = true;
        seg.show_markers = false;
        pl.series.push_back(std::move(pts));
        pl.series.push_back(std::move(seg));
        pl.ref_lines.push_back({false, best_knot, "Knot", "#DC2626", "dash"});
        out.plots.push_back(std::move(pl));
        out.analysis_summary = out.title + ": knot = " + fmt_num(best_knot, 4) +
                               ", R² = " + fmt_num(100.0 * ols.r_squared, 4) + "%";
        job.report_progress(1.0, "Done");
        return out;
    }
};

// ---- Quantile regression ----------------------------------------------------------

struct QuantileFit {
    Eigen::VectorXd beta;
    bool optimal{false};
};

// Exact minimization of sum rho_tau(y - Z b). An optimal solution interpolates r = cols(Z)
// observations, so the search moves from one such basis to a neighbour along the steepest edge,
// with an exact line search, until no edge goes down. Each optimality check costs O(n r).
QuantileFit fit_quantile(const Eigen::MatrixXd& Z, const Eigen::VectorXd& y, double tau,
                         const st::core::JobContext& job) {
    const Eigen::Index n = Z.rows();
    const Eigen::Index r = Z.cols();
    QuantileFit fit;
    const double center = y.mean();
    const double size = (y.array() - center).abs().maxCoeff();
    if (!(size > 0.0)) {
        fit.beta = Eigen::VectorXd::Zero(r);
        fit.beta(0) = center;
        fit.optimal = true;
        return fit;
    }
    const Eigen::VectorXd v = ((y.array() - center) / size).matrix();
    // Ties (repeated rows) would let the search cycle. A tiny fixed perturbation separates
    // them; the basis found stays optimal for the unperturbed data because optimality depends
    // on the signs of the residuals only.
    std::mt19937_64 rng(20240601);
    Eigen::VectorXd w(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        w(i) = v(i) + 1e-10 * (static_cast<double>(rng() >> 11) * 0x1.0p-53 - 0.5);
    }

    // Start: reweighted least squares, then the best-fitting independent observations.
    Eigen::VectorXd beta = Z.colPivHouseholderQr().solve(w);
    for (int it = 0; it < 30 && !job.is_cancelled(); ++it) {
        const Eigen::VectorXd e = w - Z * beta;
        Eigen::VectorXd k(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            k(i) = (e(i) >= 0.0 ? tau : 1.0 - tau) / std::max(std::abs(e(i)), 1e-5);
        }
        const Eigen::MatrixXd A = Z.transpose() * k.asDiagonal() * Z;
        const Eigen::VectorXd next = A.ldlt().solve(Z.transpose() * k.cwiseProduct(w));
        if (!next.allFinite()) break;
        beta = next;
    }
    std::vector<Eigen::Index> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), Eigen::Index{0});
    const Eigen::VectorXd first = (w - Z * beta).cwiseAbs();
    std::sort(order.begin(), order.end(), [&](Eigen::Index a, Eigen::Index b) { return first(a) < first(b); });
    std::vector<Eigen::Index> basis;
    std::vector<Eigen::VectorXd> span;
    for (Eigen::Index i : order) {
        Eigen::VectorXd row = Z.row(i).transpose();
        const double len = row.norm();
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& q : span) row -= q.dot(row) * q;
        }
        if (row.norm() > 1e-6 * len) {
            span.push_back(row.normalized());
            basis.push_back(i);
            if (static_cast<Eigen::Index>(basis.size()) == r) break;
        }
    }
    if (static_cast<Eigen::Index>(basis.size()) < r) {
        fit.beta = size * beta;
        fit.beta(0) += center;
        return fit;
    }

    Eigen::MatrixXd B(r, r);
    Eigen::VectorXd rhs(r);
    std::vector<std::pair<double, Eigen::Index>> breaks;
    std::vector<char> in_basis(static_cast<size_t>(n), 0);
    for (Eigen::Index i : basis) in_basis[static_cast<size_t>(i)] = 1;
    const int max_steps = 20000;
    for (int step = 0; step < max_steps && !job.is_cancelled(); ++step) {
        for (Eigen::Index j = 0; j < r; ++j) {
            B.row(j) = Z.row(basis[static_cast<size_t>(j)]);
            rhs(j) = w(basis[static_cast<size_t>(j)]);
        }
        const Eigen::PartialPivLU<Eigen::MatrixXd> lu(B);
        beta = lu.solve(rhs);
        Eigen::VectorXd e = w - Z * beta;
        Eigen::VectorXd psi(n);
        for (Eigen::Index i = 0; i < n; ++i) psi(i) = e(i) > 0.0 ? tau : tau - 1.0;
        for (Eigen::Index i : basis) psi(i) = 0.0;
        const Eigen::MatrixXd inverse = lu.inverse();
        const Eigen::VectorXd c = inverse.transpose() * (Z.transpose() * psi);
        // Moving observation j of the basis to a negative (sign +1) or positive (-1) residual.
        double steepest = -1e-10;
        Eigen::Index leave = -1;
        double sign = 1.0;
        for (Eigen::Index j = 0; j < r; ++j) {
            const double down = -c(j) + (1.0 - tau);
            const double up = c(j) + tau;
            if (down < steepest) { steepest = down; leave = j; sign = 1.0; }
            if (up < steepest) { steepest = up; leave = j; sign = -1.0; }
        }
        if (leave < 0) {
            fit.optimal = true;
            break;
        }
        const Eigen::VectorXd move = Z * (sign * inverse.col(leave));
        breaks.clear();
        for (Eigen::Index i = 0; i < n; ++i) {
            if (in_basis[static_cast<size_t>(i)] || move(i) == 0.0) continue;
            const double t = e(i) / move(i);
            if (t > 0.0) breaks.emplace_back(t, i);
        }
        std::sort(breaks.begin(), breaks.end());
        double slope = steepest;
        Eigen::Index enter = -1;
        for (const auto& [t, i] : breaks) {
            (void)t;
            slope += std::abs(move(i));
            enter = i;
            if (slope >= 0.0) break;
        }
        if (enter < 0) break;
        in_basis[static_cast<size_t>(basis[static_cast<size_t>(leave)])] = 0;
        in_basis[static_cast<size_t>(enter)] = 1;
        basis[static_cast<size_t>(leave)] = enter;
    }
    for (Eigen::Index j = 0; j < r; ++j) {
        B.row(j) = Z.row(basis[static_cast<size_t>(j)]);
        rhs(j) = v(basis[static_cast<size_t>(j)]);
    }
    fit.beta = size * B.partialPivLu().solve(rhs);
    fit.beta(0) += center;
    return fit;
}

// Percentile with linear interpolation between order statistics.
double interpolated_percentile(const std::vector<double>& sorted, double fraction) {
    const double at = fraction * static_cast<double>(sorted.size() - 1);
    const auto i = static_cast<size_t>(at);
    if (i + 1 >= sorted.size()) return sorted.back();
    return sorted[i] + (at - static_cast<double>(i)) * (sorted[i + 1] - sorted[i]);
}

// Powell's robust sandwich: density of the residuals at 0 from an Epanechnikov kernel with the
// Hall-Sheather bandwidth. NaN when the density cannot be estimated.
Eigen::MatrixXd quantile_covariance(const Eigen::MatrixXd& Z, const Eigen::VectorXd& y,
                                    const Eigen::VectorXd& e, double tau) {
    const double n = static_cast<double>(y.size());
    const Eigen::Index r = Z.cols();
    const Eigen::MatrixXd unknown = Eigen::MatrixXd::Constant(r, r, kNaN);
    const double z = normal_quantile(tau);
    const double pdf = normal_pdf(z);
    const double width = std::pow(n, -1.0 / 3.0) * std::pow(normal_quantile(0.975), 2.0 / 3.0) *
                         std::cbrt(1.5 * pdf * pdf / (2.0 * z * z + 1.0));
    if (!(tau - width > 0.0 && tau + width < 1.0)) return unknown;
    std::vector<double> sorted = eigen_to_vec(e);
    std::sort(sorted.begin(), sorted.end());
    const double iqr = interpolated_percentile(sorted, 0.75) - interpolated_percentile(sorted, 0.25);
    const double sd = std::sqrt((y.array() - y.mean()).square().mean());
    const double h = std::min(sd, iqr / 1.34) * (normal_quantile(tau + width) - normal_quantile(tau - width));
    if (!(h > 0.0)) return unknown;
    double density = 0.0;
    for (double v : sorted) {
        const double k = v / h;
        if (std::abs(k) <= 1.0) density += 0.75 * (1.0 - k * k);
    }
    density /= n * h;
    if (!(density > 0.0)) return unknown;
    Eigen::VectorXd d(y.size());
    for (Eigen::Index i = 0; i < d.size(); ++i) {
        const double a = (e(i) > 0.0 ? tau : 1.0 - tau) / density;
        d(i) = a * a;
    }
    const Eigen::MatrixXd bread = covariance_from_information(Z.transpose() * Z);
    return bread * (Z.transpose() * d.asDiagonal() * Z) * bread;
}

// =============================================================================
// 12. QUANTILEREG — Quantile Regression
// =============================================================================
class QuantileregProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("QUANTILEREG", "Quantile Regression", "Relate/Multiple Factors/Quantile Regression",
                         "Estimates conditional quantile regression parameters for quantile tau in (0, 1) by exact minimization of the check loss (linear programming), with robust kernel standard errors.",
                         {"quantile", "median", "L1", "robust regression"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Dependent Variable", InputKind::NumericColumn, true, "Response", ""},
            {"X", "Independent Variables", InputKind::NumericColumnList, true, "Predictors", ""}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"tau", "Quantile (tau)", OptionKind::Double, 0.5, 0.01, 0.99, true, {}, "0.5 = median regression"},
            {"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "CI level"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Quantile Regression Coefficients", OutputKind::Table, true, {}},
            {"summary", "Model Summary", OutputKind::Table, true, {}}
        };
    }
    std::vector<SaveItemSpec> save_items() const override {
        return {{"fitted", "Fitted Values", "QREG_FITTED", "Predicted quantile"}};
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& db,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        const auto x_list = req.input_list("X");
        auto xy_res = extract_xy(db, req, "Y", x_list, x_list.size() + 2);
        if (!xy_res) return xy_res.error();
        const auto& xy = xy_res.value();
        const double tau = std::clamp(req.option_double("tau", 0.5), 0.01, 0.99);
        const double conf = req.option_double("confidence", 95.0);
        const Eigen::Index n = xy.y.size();
        const Design d = make_design(xy.X);
        const Eigen::Index p = d.T.rows();
        const QuantileFit fit = fit_quantile(d.Z, xy.y, tau, job);
        if (job.is_cancelled()) return cancelled_error();
        const Eigen::VectorXd beta = d.T * fit.beta;
        const Eigen::VectorXd fitted = d.Z * fit.beta;
        const Eigen::VectorXd resid = xy.y - fitted;
        const double df = static_cast<double>(n - d.rank);
        const Eigen::MatrixXd cov = d.T * quantile_covariance(d.Z, xy.y, resid, tau) * d.T.transpose();
        auto check_loss = [&](const Eigen::VectorXd& e) {
            double s = 0.0;
            for (Eigen::Index i = 0; i < e.size(); ++i) {
                s += e(i) * (tau - (e(i) < 0.0 ? 1.0 : 0.0));
            }
            return s;
        };
        const double loss_fit = check_loss(resid);
        std::vector<double> ys = eigen_to_vec(xy.y);
        std::sort(ys.begin(), ys.end());
        const auto q_rank = static_cast<size_t>(std::ceil(tau * static_cast<double>(n) - 1e-9));
        const double qy = ys[std::clamp<size_t>(q_rank, 1, ys.size()) - 1];  // minimizes the check loss
        const Eigen::VectorXd y_centered_q = (xy.y.array() - qy).matrix();
        const double loss_null = check_loss(y_centered_q);
        const double pseudo_r1 = loss_null > 0.0 ? 1.0 - loss_fit / loss_null : kNaN;

        TableOutput ct;
        ct.key = "coefficients";
        ct.title = "Quantile Regression Coefficients (tau = " + fmt_num(tau, 3) + ")";
        ct.headers = {"Parameter", "Estimate", "Std. Error", "t Statistic", "P-Value",
                      "Lower " + fmt_num(conf, 3) + "% CI", "Upper " + fmt_num(conf, 3) + "% CI"};
        const std::vector<std::string> terms = with_constant(xy.x_names);
        const double tc = t_crit(conf, df);
        ProcedureOutput out;
        for (Eigen::Index j = 0; j < p; ++j) {
            const std::string& name = terms[static_cast<size_t>(j)];
            if (d.aliased[static_cast<size_t>(j)]) {
                ct.rows.push_back({name, std::monostate{}, std::monostate{}, std::monostate{}, std::monostate{},
                                   std::monostate{}, std::monostate{}});
                continue;
            }
            const double se = cov(j, j) > 0.0 ? std::sqrt(cov(j, j)) : kNaN;
            const double t = wald_ratio(beta(j), se);
            ct.rows.push_back({name, beta(j), se, t, two_sided_t_p(t, df), beta(j) - tc * se, beta(j) + tc * se});
            out.scalars["beta_" + std::to_string(j)] = beta(j);
            out.scalars["se_" + std::to_string(j)] = se;
        }
        ct.footnotes.push_back("Standard errors: robust sandwich with an Epanechnikov kernel and Hall-Sheather bandwidth.");
        if (const std::string alias = aliased_warning(d.aliased, terms); !alias.empty()) out.warnings.push_back(alias);
        if (!fit.optimal) {
            out.warnings.push_back("The minimization stopped at the iteration limit; the estimates may not be optimal.");
        }

        TableOutput sm;
        sm.key = "summary";
        sm.title = "Quantile Model Summary";
        sm.headers = {"Statistic", "Value"};
        sm.rows = {
            {"Quantile (tau)", tau},
            {"Check Loss (Model)", loss_fit},
            {"Check Loss (Null)", loss_null},
            {"Pseudo R1 (Koenker-Machado)", pseudo_r1},
            {"Observations", static_cast<int64_t>(n)}
        };

        out.procedure_id = "QUANTILEREG";
        out.title = "Quantile Regression (tau = " + fmt_num(tau, 3) + ") — " + xy.y_name;
        out.scalars["tau"] = tau;
        out.scalars["pseudo_r1"] = pseudo_r1;
        out.scalars["check_loss"] = loss_fit;
        out.scalars["converged"] = fit.optimal ? 1.0 : 0.0;
        out.tables.push_back(std::move(ct));
        out.tables.push_back(std::move(sm));
        out.saveable_columns.push_back(make_saved_numeric("fitted", "QREG_FITTED", xy.max_rows, xy.rows, eigen_to_vec(fitted)));
        out.analysis_summary = out.title + ": Pseudo R1 = " + fmt_num(pseudo_r1, 4);
        job.report_progress(1.0, "Done");
        return out;
    }
};

}  // namespace

void register_nonlinear_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<NonlinregProcedure>());
    registry.register_procedure(std::make_shared<PiecewiseProcedure>());
    registry.register_procedure(std::make_shared<QuantileregProcedure>());
}

}  // namespace st::proc::relate
