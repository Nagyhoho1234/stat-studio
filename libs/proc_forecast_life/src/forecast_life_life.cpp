// =============================================================================
//  forecast_life_life.cpp — WEIBULL, LIFEREG, COXPH, LIFETABLE_INT,
//                           LIFETABLE_TIME
// =============================================================================

#include "forecast_life_common.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::fl_detail {
namespace {

using namespace st::engine;

struct SurvivalData {
    std::vector<double> time;
    std::vector<int> event;  // 1 = failure/event, 0 = right-censored
    size_t n_events{0};
    size_t n_censored{0};
};

st::core::Result<SurvivalData> extract_survival_data(
    const st::model::DataBook& db,
    const ProcedureRequest& req,
    const std::string& time_key,
    const std::string& censor_key,
    bool require_positive = true) {
    const std::string t_name = req.input_str(time_key);
    if (t_name.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Missing required input column: " + time_key);
    }
    const auto* t_col = db.resolve_column(t_name);
    if (!t_col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column not found: " + t_name);
    }
    const std::string c_name = req.input_str(censor_key);
    const st::model::Column* c_col = c_name.empty() ? nullptr : db.resolve_column(c_name);

    SurvivalData sd;
    const size_t n = t_col->size();
    for (size_t r = 0; r < n; ++r) {
        if (req.is_row_excluded(r)) continue;
        const double t = t_col->as_double(r);
        if (!st::core::is_finite_data(t)) continue;
        if (require_positive && t <= 0.0) continue;
        const int ev = c_col ? parse_event_flag(*c_col, r) : 1;
        sd.time.push_back(t);
        sd.event.push_back(ev);
        if (ev) ++sd.n_events; else ++sd.n_censored;
    }
    if (sd.n_events < 1) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "At least one uncensored failure event is required");
    }
    return sd;
}

// -----------------------------------------------------------------------------
// 6. WEIBULL — 2-Parameter & Right-Censored Weibull MLE Analysis
// -----------------------------------------------------------------------------
class WeibullProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "WEIBULL",
            "Weibull Analysis",
            "Describe/Reliability/Weibull Analysis",
            "Describe",
            "Fits a 2-parameter Weibull distribution with optional right-censoring via MLE. "
            "Computes shape, scale, MTTF, B-life quantiles (B10/B50/B90), and reliability/hazard/probability plots.",
            "Weibull Analysis.md",
            {"weibull", "reliability", "mle", "censored", "b10", "mttf", "hazard"},
            {"WEIBULL_ANALYSIS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Failure / Censoring Time", InputKind::NumericColumn, true, "Positive failure or censoring times"},
            {"Censoring", "Event Indicator (1=Fail, 0=Cens)", InputKind::AnyColumn, false, "Optional censoring indicator"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for parameter and quantile intervals"},
            {"BQuantiles", "B-Life Percentiles (%)", OptionKind::String, "1,5,10,50,90,95", 0.0, 0.0, false, {},
             "Comma-separated unreliability percentiles for B-life table"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"parameters", "Weibull MLE Parameters", OutputKind::Table, true, {}},
            {"quantiles", "B-Life Quantiles", OutputKind::Table, true, {}},
            {"reliability_plot", "Reliability Function R(t)", OutputKind::Plot, true, {}},
            {"hazard_plot", "Hazard Function h(t)", OutputKind::Plot, true, {}},
            {"prob_plot", "Weibull Probability Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        auto sd_res = extract_survival_data(databook, req, "Time", "Censoring", true);
        if (!sd_res) return sd_res.error();
        const auto& sd = *sd_res;
        if (sd.time.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "WEIBULL requires at least 2 positive observations");
        }

        const size_t n = sd.time.size();
        std::vector<double> log_t(n);
        double mean_lt = 0.0;
        for (size_t i = 0; i < n; ++i) {
            log_t[i] = std::log(sd.time[i]);
            mean_lt += log_t[i];
        }
        mean_lt /= static_cast<double>(n);
        double var_lt = 0.0;
        for (double lt : log_t) {
            const double d = lt - mean_lt;
            var_lt += d * d;
        }
        var_lt /= static_cast<double>(std::max<size_t>(1, n - 1));
        const double sd_lt = std::sqrt(std::max(var_lt, 1e-6));

        // Initial guess from SEV moments: sd(log T) = pi / (sqrt(6) * beta)
        const double beta0 = std::clamp(1.28255 / sd_lt, 0.2, 20.0);
        const double eta0 = std::max(1e-6, std::exp(mean_lt + 0.57721566 / beta0));

        // Negative log-likelihood in theta = (log(beta), log(eta))
        auto nll = [&](const std::vector<double>& th) -> double {
            const double log_b = std::clamp(th[0], -5.0, 5.0);
            const double log_e = std::clamp(th[1], -30.0, 30.0);
            const double b = std::exp(log_b);
            double ll = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double z = b * (log_t[i] - log_e);
                const double ez = std::exp(std::clamp(z, -50.0, 50.0));
                if (sd.event[i]) {
                    ll += log_b - log_e + (b - 1.0) * (log_t[i] - log_e) - ez;
                } else {
                    ll -= ez;
                }
            }
            return std::isfinite(ll) ? (-ll) : 1e30;
        };

        const auto opt = st::math::nelder_mead(nll, {std::log(beta0), std::log(eta0)}, 0.15, 1e-10, 3000);
        const double log_beta = opt.x[0];
        const double log_eta = opt.x[1];
        const double shape = std::exp(log_beta);
        const double scale = std::exp(log_eta);
        const double max_ll = -opt.fval;

        const Eigen::MatrixXd H = numerical_hessian(nll, opt.x, 1e-4);
        const Eigen::MatrixXd cov_log = safe_invert_psd(H);
        const double se_log_beta = std::sqrt(std::max(0.0, cov_log(0, 0)));
        const double se_log_eta = std::sqrt(std::max(0.0, cov_log(1, 1)));
        const double se_shape = shape * se_log_beta;
        const double se_scale = scale * se_log_eta;

        const double conf_pct = get_confidence_pct(req);
        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * conf_pct / 100.0);
        const double shape_lo = std::exp(log_beta - z_crit * se_log_beta);
        const double shape_hi = std::exp(log_beta + z_crit * se_log_beta);
        const double scale_lo = std::exp(log_eta - z_crit * se_log_eta);
        const double scale_hi = std::exp(log_eta + z_crit * se_log_eta);

        const double mttf = scale * std::tgamma(1.0 + 1.0 / shape);
        const double b10 = st::math::weibull_quantile(0.10, shape, scale);
        const double b50 = st::math::weibull_quantile(0.50, shape, scale);
        const double b90 = st::math::weibull_quantile(0.90, shape, scale);
        const double aic = -2.0 * max_ll + 4.0;
        const double bic = -2.0 * max_ll + 2.0 * std::log(static_cast<double>(n));

        ProcedureOutput out;
        out.procedure_id = "WEIBULL";
        out.title = "Weibull Reliability Analysis";
        out.scalars["shape"] = shape;
        out.scalars["scale"] = scale;
        out.scalars["se_shape"] = se_shape;
        out.scalars["se_scale"] = se_scale;
        out.scalars["mttf"] = mttf;
        out.scalars["b10"] = b10;
        out.scalars["b50"] = b50;
        out.scalars["b90"] = b90;
        out.scalars["log_likelihood"] = max_ll;
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        out.scalars["n_events"] = static_cast<double>(sd.n_events);
        out.scalars["n_censored"] = static_cast<double>(sd.n_censored);

        out.analysis_summary = "Weibull MLE (events=" + std::to_string(sd.n_events) +
            ", censored=" + std::to_string(sd.n_censored) + "): shape = " + fmt_num(shape) +
            ", scale = " + fmt_num(scale) + ", MTTF = " + fmt_num(mttf) +
            ", B10 = " + fmt_num(b10) + ", B50 = " + fmt_num(b50) + ".";

        if (req.output_enabled("parameters")) {
            TableOutput t;
            t.key = "parameters";
            t.title = "Weibull MLE Parameter Estimates (" + fmt_num(conf_pct, 4) + "% CI)";
            t.headers = {"Parameter", "Estimate", "Std. Error", "Lower CI", "Upper CI"};
            t.rows = {
                {cell_str("Shape (beta)"), cell_num(shape), cell_num(se_shape), cell_num(shape_lo), cell_num(shape_hi)},
                {cell_str("Scale (eta)"), cell_num(scale), cell_num(se_scale), cell_num(scale_lo), cell_num(scale_hi)},
                {cell_str("MTTF"), cell_num(mttf), std::monostate{}, std::monostate{}, std::monostate{}},
                {cell_str("Log-Likelihood"), cell_num(max_ll), std::monostate{}, std::monostate{}, std::monostate{}},
                {cell_str("AIC"), cell_num(aic), std::monostate{}, std::monostate{}, std::monostate{}},
                {cell_str("BIC"), cell_num(bic), std::monostate{}, std::monostate{}, std::monostate{}}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("quantiles")) {
            std::vector<double> pcts = parse_double_list(req.option_str("BQuantiles", "1,5,10,50,90,95"));
            if (pcts.empty()) pcts = {1.0, 5.0, 10.0, 50.0, 90.0, 95.0};
            TableOutput t;
            t.key = "quantiles";
            t.title = "B-Life Quantiles (Failure Time Percentiles)";
            t.headers = {"Percent Failed", "Time Quantile", "Lower CI", "Upper CI"};
            for (double pct : pcts) {
                if (pct <= 0.0 || pct >= 100.0) continue;
                const double p = pct / 100.0;
                const double c_p = std::log(-std::log(1.0 - p));
                const double log_tp = log_eta + c_p / shape;
                // Delta method gradient w.r.t. (log_beta, log_eta)
                const double g0 = -c_p / shape;
                const double g1 = 1.0;
                const double var_ltp = g0 * g0 * cov_log(0, 0) +
                                       2.0 * g0 * g1 * cov_log(0, 1) +
                                       g1 * g1 * cov_log(1, 1);
                const double se_ltp = std::sqrt(std::max(0.0, var_ltp));
                t.rows.push_back({
                    cell_num(pct),
                    cell_num(std::exp(log_tp)),
                    cell_num(std::exp(log_tp - z_crit * se_ltp)),
                    cell_num(std::exp(log_tp + z_crit * se_ltp))
                });
            }
            out.tables.push_back(std::move(t));
        }

        // Plotting grid
        double t_max = 0.0;
        for (double tv : sd.time) t_max = std::max(t_max, tv);
        const double grid_max = std::max(t_max * 1.1, st::math::weibull_quantile(0.98, shape, scale));
        constexpr int kGrid = 100;
        std::vector<double> gx(kGrid), gr(kGrid), gh(kGrid);
        for (int i = 0; i < kGrid; ++i) {
            const double tv = grid_max * static_cast<double>(i + 1) / static_cast<double>(kGrid);
            gx[static_cast<size_t>(i)] = tv;
            gr[static_cast<size_t>(i)] = 1.0 - st::math::weibull_cdf(tv, shape, scale);
            const double ratio = tv / scale;
            gh[static_cast<size_t>(i)] = (shape / scale) * std::pow(std::max(ratio, 1e-12), shape - 1.0);
        }

        if (req.output_enabled("reliability_plot")) {
            PlotSpec p;
            p.key = "reliability_plot";
            p.title = "Weibull Reliability Function R(t)";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Reliability R(t)";
            p.has_y_bounds = true; p.y_min = 0.0; p.y_max = 1.0;
            PlotSeries s{"R(t)", PlotKind::Line, gx, gr};
            s.show_line = true; s.show_markers = false; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("hazard_plot")) {
            PlotSpec p;
            p.key = "hazard_plot";
            p.title = "Weibull Hazard Function h(t)";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Hazard Rate h(t)";
            PlotSeries s{"h(t)", PlotKind::Line, gx, gh};
            s.show_line = true; s.show_markers = false; s.color = "#DC2626";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("prob_plot")) {
            // Kaplan-Meier median ranks for failure points
            std::vector<size_t> order(n);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return sd.time[a] < sd.time[b]; });
            PlotSeries pts;
            pts.name = "Failures";
            pts.kind = PlotKind::Scatter;
            pts.show_markers = true; pts.show_line = false; pts.color = "#2563EB";
            double km_s = 1.0;
            size_t i = 0;
            while (i < n) {
                const double t_cur = sd.time[order[i]];
                size_t d_i = 0;
                const size_t n_risk = n - i;
                while (i < n && sd.time[order[i]] == t_cur) {
                    if (sd.event[order[i]]) ++d_i;
                    ++i;
                }
                if (d_i > 0) {
                    const double s_prev = km_s;
                    km_s *= (1.0 - static_cast<double>(d_i) / static_cast<double>(n_risk));
                    const double f_mid = std::clamp(1.0 - 0.5 * (s_prev + km_s), 1e-4, 1.0 - 1e-4);
                    pts.x.push_back(std::log(t_cur));
                    pts.y.push_back(std::log(-std::log(1.0 - f_mid)));
                }
            }
            PlotSeries fit;
            fit.name = "Weibull Fit";
            fit.kind = PlotKind::Line;
            fit.show_line = true; fit.show_markers = false; fit.color = "#DC2626";
            const double x_lo = pts.x.empty() ? std::log(grid_max * 0.01) : pts.x.front();
            const double x_hi = pts.x.empty() ? std::log(grid_max) : pts.x.back();
            fit.x = {x_lo, x_hi};
            fit.y = {shape * (x_lo - log_eta), shape * (x_hi - log_eta)};

            PlotSpec p;
            p.key = "prob_plot";
            p.title = "Weibull Probability Plot";
            p.kind = PlotKind::ProbabilityPlot;
            p.x_label = "ln(Time)";
            p.y_label = "ln(-ln(1 - F(t)))";
            p.series.push_back(std::move(pts));
            p.series.push_back(std::move(fit));
            out.plots.push_back(std::move(p));
        }

        return out;
    }
};

// -----------------------------------------------------------------------------
// 7. LIFEREG — Accelerated Failure Time (AFT) Life Data Regression
// -----------------------------------------------------------------------------
class LifeRegProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "LIFEREG",
            "Life Data Regression",
            "Describe/Reliability/Life Data Regression",
            "Describe",
            "Fits parametric Accelerated Failure Time (Weibull, Lognormal, Normal) "
            "regression models with right-censoring via maximum likelihood.",
            "Life Data Regression.md",
            {"aft", "lifereg", "survival-regression", "weibull", "lognormal", "censored"},
            {"AFT"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Failure / Censoring Time", InputKind::NumericColumn, true, "Response time column"},
            {"Censoring", "Event Indicator (1=Fail, 0=Cens)", InputKind::AnyColumn, false, "Optional censoring column"},
            {"Predictors", "Covariates (X)", InputKind::NumericColumnList, true, "Predictor columns"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Distribution", "Error Distribution", OptionKind::Enum, "Weibull", 0.0, 0.0, false,
             {"Weibull", "Lognormal", "Normal"}, "AFT parametric family"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for coefficient intervals"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "AFT Parameter Estimates", OutputKind::Table, true, {}},
            {"fit_summary", "Model Fit Statistics", OutputKind::Table, true, {}},
            {"fitted_plot", "Observed vs. Predicted Median Time", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto* t_col = databook.resolve_column(req.input_str("Time"));
        if (!t_col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Time column not found");
        }
        const std::string c_name = req.input_str("Censoring");
        const st::model::Column* c_col = c_name.empty() ? nullptr : databook.resolve_column(c_name);
        const auto x_names = req.input_list("Predictors");
        if (x_names.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "At least one predictor is required");
        }
        std::vector<const st::model::Column*> x_cols;
        for (const auto& xn : x_names) {
            const auto* xc = databook.resolve_column(xn);
            if (!xc) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Predictor not found: " + xn);
            x_cols.push_back(xc);
        }

        const std::string dist_str = to_lower_copy(req.option_str("Distribution", "Weibull"));
        const bool is_normal = (dist_str == "normal");
        const bool is_lognormal = (dist_str == "lognormal");
        const bool log_y = !is_normal;

        std::vector<const st::model::Column*> all_cols;
        all_cols.push_back(t_col);
        for (auto* xc : x_cols) all_cols.push_back(xc);
        std::vector<std::vector<double>> aligned;
        std::vector<size_t> kept_rows;
        if (!extract_aligned_columns(all_cols, req, aligned, &kept_rows)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No complete observations");
        }

        // Filter non-positive times if Weibull / Lognormal
        std::vector<double> t_vals, y_vals;
        std::vector<int> ev_vals;
        std::vector<std::vector<double>> x_rows;
        size_t n_events = 0;
        const size_t p_cov = x_cols.size();
        for (size_t i = 0; i < aligned[0].size(); ++i) {
            const double tv = aligned[0][i];
            if (log_y && tv <= 0.0) continue;
            t_vals.push_back(tv);
            y_vals.push_back(log_y ? std::log(tv) : tv);
            const int ev = c_col ? parse_event_flag(*c_col, kept_rows[i]) : 1;
            ev_vals.push_back(ev);
            if (ev) ++n_events;
            std::vector<double> xr(p_cov + 1, 1.0);
            for (size_t j = 0; j < p_cov; ++j) xr[j + 1] = aligned[j + 1][i];
            x_rows.push_back(std::move(xr));
        }

        const size_t n = t_vals.size();
        const size_t k_beta = p_cov + 1;
        if (n <= k_beta + 1 || n_events < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Insufficient observations/events for LIFEREG");
        }

        Eigen::MatrixXd X(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k_beta));
        Eigen::VectorXd yv(static_cast<Eigen::Index>(n));
        for (size_t i = 0; i < n; ++i) {
            yv(static_cast<Eigen::Index>(i)) = y_vals[i];
            for (size_t j = 0; j < k_beta; ++j) {
                X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = x_rows[i][j];
            }
        }

        // Standardize predictors (cols 1..p_cov) for numerical optimization stability.
        std::vector<double> x_mean(p_cov, 0.0), x_sd(p_cov, 1.0);
        Eigen::MatrixXd Xs = X;
        for (size_t j = 0; j < p_cov; ++j) {
            const auto col_idx = static_cast<Eigen::Index>(j + 1);
            x_mean[j] = X.col(col_idx).mean();
            double ss = (X.col(col_idx).array() - x_mean[j]).square().sum();
            x_sd[j] = std::sqrt(std::max(ss / static_cast<double>(n - 1), 1e-12));
            Xs.col(col_idx) = (X.col(col_idx).array() - x_mean[j]) / x_sd[j];
        }

        // Initialize from OLS on (possibly logged) response.
        auto ols = st::math::fit_ols(Xs, yv, true);
        std::vector<double> th0(k_beta + 1, 0.0);
        if (ols) {
            for (size_t j = 0; j < k_beta; ++j) th0[j] = ols->beta(static_cast<Eigen::Index>(j));
            th0[k_beta] = std::log(std::max(ols->rmse, 1e-3));
        } else {
            th0[0] = yv.mean();
            th0[k_beta] = std::log(1.0);
        }

        auto nll_fn = [&](const std::vector<double>& th, const Eigen::MatrixXd& M, size_t kb) -> double {
            const double log_sig = std::clamp(th[kb], -10.0, 10.0);
            const double sig = std::exp(log_sig);
            double ll = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double eta = 0.0;
                for (size_t j = 0; j < kb; ++j) {
                    eta += M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) * th[j];
                }
                const double z = (y_vals[i] - eta) / sig;
                if (ev_vals[i]) {
                    if (log_y) ll -= y_vals[i];
                    if (is_normal || is_lognormal) {
                        ll += -log_sig - 0.5 * std::log(2.0 * std::numbers::pi) - 0.5 * z * z;
                    } else {
                        ll += -log_sig + sev_log_pdf(z);
                    }
                } else {
                    if (is_normal || is_lognormal) {
                        const double surv = std::max(1.0 - st::math::normal_cdf(z), 1e-300);
                        ll += std::log(surv);
                    } else {
                        ll += sev_log_survival(z);
                    }
                }
            }
            return std::isfinite(ll) ? (-ll) : 1e30;
        };

        auto obj = [&](const std::vector<double>& th) { return nll_fn(th, Xs, k_beta); };
        const auto opt = st::math::nelder_mead(obj, th0, 0.15, 1e-9, 5000);
        const double max_ll = -opt.fval;

        // Intercept-only null model for LR test
        Eigen::MatrixXd X0 = Eigen::MatrixXd::Ones(static_cast<Eigen::Index>(n), 1);
        auto obj0 = [&](const std::vector<double>& th) { return nll_fn(th, X0, 1); };
        const auto opt0 = st::math::nelder_mead(obj0, {th0[0], th0[k_beta]}, 0.15, 1e-9, 2000);
        const double null_ll = -opt0.fval;
        const double lr_chi2 = std::max(0.0, 2.0 * (max_ll - null_ll));
        const double lr_p = 1.0 - st::math::chi2_cdf(lr_chi2, static_cast<double>(p_cov));

        // Unstandardize coefficients and covariance via Jacobian J: theta_orig = J * theta_std + const
        const Eigen::MatrixXd H_s = numerical_hessian(obj, opt.x, 1e-4);
        const Eigen::MatrixXd cov_s = safe_invert_psd(H_s);

        const int kp = static_cast<int>(k_beta + 1);
        Eigen::VectorXd beta_orig = Eigen::VectorXd::Zero(kp);
        Eigen::MatrixXd J = Eigen::MatrixXd::Identity(kp, kp);
        beta_orig(0) = opt.x[0];
        for (size_t j = 0; j < p_cov; ++j) {
            const auto jj = static_cast<Eigen::Index>(j + 1);
            const double bj = opt.x[j + 1] / x_sd[j];
            beta_orig(jj) = bj;
            beta_orig(0) -= bj * x_mean[j];
            J(jj, jj) = 1.0 / x_sd[j];
            J(0, jj) = -x_mean[j] / x_sd[j];
        }
        const double scale_est = std::exp(opt.x[k_beta]);
        beta_orig(static_cast<Eigen::Index>(k_beta)) = scale_est;
        J(static_cast<Eigen::Index>(k_beta), static_cast<Eigen::Index>(k_beta)) = scale_est;
        const Eigen::MatrixXd cov_orig = J * cov_s * J.transpose();

        const double conf_pct = get_confidence_pct(req);
        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * conf_pct / 100.0);
        const double aic = -2.0 * max_ll + 2.0 * static_cast<double>(kp);
        const double bic = -2.0 * max_ll + static_cast<double>(kp) * std::log(static_cast<double>(n));

        const std::string dist_label = is_normal ? "Normal" : (is_lognormal ? "Lognormal" : "Weibull");
        ProcedureOutput out;
        out.procedure_id = "LIFEREG";
        out.title = "Life Data Regression (" + dist_label + " AFT)";
        out.scalars["log_likelihood"] = max_ll;
        out.scalars["lr_chi2"] = lr_chi2;
        out.scalars["lr_pvalue"] = lr_p;
        out.scalars["scale"] = scale_est;
        out.scalars["intercept"] = beta_orig(0);
        out.scalars["slope_1"] = beta_orig(1);
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        out.analysis_summary = dist_label + " AFT regression (n=" + std::to_string(n) +
            ", events=" + std::to_string(n_events) + "): scale = " + fmt_num(scale_est) +
            ", LR chi2(" + std::to_string(p_cov) + ") = " + fmt_num(lr_chi2) +
            " (p = " + fmt_num(lr_p) + "), AIC = " + fmt_num(aic) + ".";

        if (req.output_enabled("coefficients")) {
            TableOutput t;
            t.key = "coefficients";
            t.title = "AFT Maximum Likelihood Estimates";
            t.headers = {"Parameter", "Estimate", "Std. Error", "z-Statistic", "p-value", "Lower CI", "Upper CI"};
            for (int j = 0; j < kp; ++j) {
                std::string pname = (j == 0) ? "Intercept"
                    : (j == kp - 1) ? "Scale (sigma)"
                    : x_cols[static_cast<size_t>(j - 1)]->name;
                const double est = beta_orig(j);
                const double se = std::sqrt(std::max(0.0, cov_orig(j, j)));
                const double zval = (se > 1e-12) ? (est / se) : kNaN;
                const double pval = std::isfinite(zval) ? (2.0 * (1.0 - st::math::normal_cdf(std::abs(zval)))) : kNaN;
                t.rows.push_back({
                    cell_str(std::move(pname)),
                    cell_num(est),
                    cell_num(se),
                    cell_num(zval),
                    cell_num(pval),
                    cell_num(est - z_crit * se),
                    cell_num(est + z_crit * se)
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("fit_summary")) {
            TableOutput t;
            t.key = "fit_summary";
            t.title = "Model Fit Summary";
            t.headers = {"Statistic", "Value"};
            t.rows = {
                {cell_str("Distribution"), cell_str(dist_label)},
                {cell_str("Observations"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Events"), cell_int(static_cast<int64_t>(n_events))},
                {cell_str("Right-Censored"), cell_int(static_cast<int64_t>(n - n_events))},
                {cell_str("Log-Likelihood"), cell_num(max_ll)},
                {cell_str("Null Log-Likelihood"), cell_num(null_ll)},
                {cell_str("LR Chi-Square"), cell_num(lr_chi2)},
                {cell_str("LR p-value"), cell_num(lr_p)},
                {cell_str("AIC"), cell_num(aic)},
                {cell_str("BIC"), cell_num(bic)}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("fitted_plot")) {
            std::vector<double> pred_med(n);
            const double med_shift = (is_normal || is_lognormal) ? 0.0 : std::log(std::log(2.0));
            for (size_t i = 0; i < n; ++i) {
                double eta = 0.0;
                for (size_t j = 0; j < k_beta; ++j) {
                    eta += X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) * beta_orig(static_cast<Eigen::Index>(j));
                }
                const double med_y = eta + scale_est * med_shift;
                pred_med[i] = log_y ? std::exp(std::clamp(med_y, -30.0, 30.0)) : med_y;
            }
            PlotSpec p;
            p.key = "fitted_plot";
            p.title = "Observed Time vs. Predicted Median Time";
            p.kind = PlotKind::Scatter;
            p.x_label = "Predicted Median Time";
            p.y_label = "Observed Time";
            PlotSeries s{"Observations", PlotKind::Scatter, pred_med, t_vals};
            s.show_markers = true; s.show_line = false; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        return out;
    }
};

// -----------------------------------------------------------------------------
// 8. COXPH — Cox Proportional Hazards Regression (Newton-Raphson + Breslow)
// -----------------------------------------------------------------------------
class CoxPhProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "COXPH",
            "Cox Proportional Hazards",
            "Describe/Survival/Cox Proportional Hazards",
            "Describe",
            "Fits Cox proportional hazards semi-parametric survival regression via "
            "Newton-Raphson maximization of the Breslow partial likelihood with baseline survival curve.",
            "Cox Proportional Hazards.md",
            {"cox", "proportional-hazards", "survival", "hazard-ratio", "breslow"},
            {"COX"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Survival Time", InputKind::NumericColumn, true, "Time to event or censoring"},
            {"Censoring", "Event Indicator (1=Event, 0=Cens)", InputKind::AnyColumn, false, "Optional event flag"},
            {"Predictors", "Covariates (X)", InputKind::NumericColumnList, true, "Predictor columns"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for hazard ratios"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Cox Regression Coefficients & Hazard Ratios", OutputKind::Table, true, {}},
            {"baseline", "Breslow Baseline Survival Curve", OutputKind::Table, true, {}},
            {"survival_plot", "Baseline Survival Function S0(t)", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto* t_col = databook.resolve_column(req.input_str("Time"));
        if (!t_col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Time column not found");
        }
        const std::string c_name = req.input_str("Censoring");
        const st::model::Column* c_col = c_name.empty() ? nullptr : databook.resolve_column(c_name);
        const auto x_names = req.input_list("Predictors");
        if (x_names.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "At least one predictor is required");
        }
        std::vector<const st::model::Column*> x_cols;
        for (const auto& xn : x_names) {
            const auto* xc = databook.resolve_column(xn);
            if (!xc) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Predictor not found: " + xn);
            x_cols.push_back(xc);
        }

        std::vector<const st::model::Column*> all_cols;
        all_cols.push_back(t_col);
        for (auto* xc : x_cols) all_cols.push_back(xc);
        std::vector<std::vector<double>> aligned;
        std::vector<size_t> kept_rows;
        if (!extract_aligned_columns(all_cols, req, aligned, &kept_rows)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No complete observations");
        }

        const size_t n = aligned[0].size();
        const int p = static_cast<int>(x_cols.size());
        if (n < static_cast<size_t>(p + 2)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Too few observations for COXPH");
        }

        // Sort observations ascending by time.
        std::vector<size_t> ord(n);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return aligned[0][a] < aligned[0][b]; });

        std::vector<double> t(n);
        std::vector<int> ev(n);
        Eigen::MatrixXd X(static_cast<Eigen::Index>(n), p);
        size_t n_events = 0;
        for (size_t i = 0; i < n; ++i) {
            const size_t src = ord[i];
            t[i] = aligned[0][src];
            ev[i] = c_col ? parse_event_flag(*c_col, kept_rows[src]) : 1;
            if (ev[i]) ++n_events;
            for (int j = 0; j < p; ++j) {
                X(static_cast<Eigen::Index>(i), j) = aligned[static_cast<size_t>(j + 1)][src];
            }
        }
        if (n_events < 1) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 1 event is required");
        }

        // Center covariates for stability (cancels out of partial likelihood!)
        const Eigen::RowVectorXd x_mean = X.colwise().mean();
        const Eigen::MatrixXd Xc = X.rowwise() - x_mean;

        // Breslow partial log-likelihood, gradient, and negative Hessian (information matrix)
        auto eval_cox = [&](const Eigen::VectorXd& beta, Eigen::VectorXd* grad, Eigen::MatrixXd* info) -> double {
            Eigen::VectorXd eta = Xc * beta;
            double max_eta = eta.maxCoeff();
            Eigen::VectorXd w = (eta.array() - max_eta).exp();

            double ll = 0.0;
            if (grad) grad->setZero(p);
            if (info) info->setZero(p, p);

            // Reverse cumulative sums for risk sets R(t_i) = {j: t_j >= t_i}
            double s0 = 0.0;
            Eigen::VectorXd s1 = Eigen::VectorXd::Zero(p);
            Eigen::MatrixXd s2 = Eigen::MatrixXd::Zero(p, p);

            // Process ties grouped by identical time descending.
            size_t i = n;
            while (i > 0) {
                const double t_cur = t[i - 1];
                size_t grp_start = i;
                while (grp_start > 0 && t[grp_start - 1] == t_cur) {
                    --grp_start;
                }
                // Add all observations at t_cur into risk set before scoring events at t_cur.
                size_t d_k = 0;
                Eigen::VectorXd x_sum = Eigen::VectorXd::Zero(p);
                double eta_sum = 0.0;
                for (size_t idx = grp_start; idx < i; ++idx) {
                    const auto r = static_cast<Eigen::Index>(idx);
                    const double wi = w(r);
                    const Eigen::VectorXd xi = Xc.row(r).transpose();
                    s0 += wi;
                    s1 += wi * xi;
                    if (info) s2 += wi * (xi * xi.transpose());
                    if (ev[idx]) {
                        ++d_k;
                        eta_sum += eta(r);
                        x_sum += xi;
                    }
                }
                if (d_k > 0 && s0 > 0.0) {
                    const double dd = static_cast<double>(d_k);
                    ll += eta_sum - dd * (std::log(s0) + max_eta);
                    const Eigen::VectorXd xbar = s1 / s0;
                    if (grad) *grad += x_sum - dd * xbar;
                    if (info) *info += dd * (s2 / s0 - xbar * xbar.transpose());
                }
                i = grp_start;
            }
            return ll;
        };

        Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);
        Eigen::VectorXd grad(p);
        Eigen::MatrixXd info(p, p);
        const double null_ll = eval_cox(beta, nullptr, nullptr);
        double cur_ll = null_ll;

        for (int iter = 0; iter < 50; ++iter) {
            cur_ll = eval_cox(beta, &grad, &info);
            // Ridge safeguard if near-singular
            Eigen::MatrixXd info_reg = info;
            for (int j = 0; j < p; ++j) info_reg(j, j) += 1e-10;
            const Eigen::VectorXd step = info_reg.ldlt().solve(grad);
            if (!step.allFinite()) break;
            double alpha = 1.0;
            Eigen::VectorXd best_beta = beta;
            double best_ll = cur_ll;
            bool accepted = false;
            for (int ls = 0; ls < 12; ++ls) {
                const Eigen::VectorXd cand = beta + alpha * step;
                const double cand_ll = eval_cox(cand, nullptr, nullptr);
                if (std::isfinite(cand_ll) && cand_ll >= cur_ll - 1e-10) {
                    best_beta = cand;
                    best_ll = cand_ll;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) break;
            const double delta = (best_beta - beta).norm();
            beta = best_beta;
            cur_ll = best_ll;
            if (delta < 1e-8) break;
        }
        eval_cox(beta, &grad, &info);
        const Eigen::MatrixXd cov = safe_invert_psd(info);

        const double lr_chi2 = std::max(0.0, 2.0 * (cur_ll - null_ll));
        const double lr_p = 1.0 - st::math::chi2_cdf(lr_chi2, static_cast<double>(p));
        const double conf_pct = get_confidence_pct(req);
        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * conf_pct / 100.0);

        // Breslow baseline cumulative hazard H0(t) & baseline survival S0(t) at centered covariates
        std::vector<double> base_t, base_h0, base_s0;
        const Eigen::VectorXd eta = Xc * beta;
        const Eigen::VectorXd exp_eta = eta.array().exp();
        double cum_h0 = 0.0;
        size_t i = 0;
        while (i < n) {
            const double t_cur = t[i];
            size_t d_k = 0;
            size_t grp_end = i;
            while (grp_end < n && t[grp_end] == t_cur) {
                if (ev[grp_end]) ++d_k;
                ++grp_end;
            }
            if (d_k > 0) {
                double risk_sum = 0.0;
                for (size_t j = i; j < n; ++j) risk_sum += exp_eta(static_cast<Eigen::Index>(j));
                if (risk_sum > 0.0) {
                    cum_h0 += static_cast<double>(d_k) / risk_sum;
                    base_t.push_back(t_cur);
                    base_h0.push_back(cum_h0);
                    base_s0.push_back(std::exp(-cum_h0));
                }
            }
            i = grp_end;
        }

        ProcedureOutput out;
        out.procedure_id = "COXPH";
        out.title = "Cox Proportional Hazards Regression";
        out.scalars["log_likelihood"] = cur_ll;
        out.scalars["null_log_likelihood"] = null_ll;
        out.scalars["lr_chi2"] = lr_chi2;
        out.scalars["lr_pvalue"] = lr_p;
        out.scalars["beta_1"] = beta(0);
        out.scalars["hr_1"] = std::exp(beta(0));
        out.scalars["n_events"] = static_cast<double>(n_events);
        out.analysis_summary = "Cox PH regression (n=" + std::to_string(n) +
            ", events=" + std::to_string(n_events) + "): partial logL = " + fmt_num(cur_ll) +
            ", LR chi2(" + std::to_string(p) + ") = " + fmt_num(lr_chi2) +
            " (p = " + fmt_num(lr_p) + "), HR(" + x_cols[0]->name + ") = " + fmt_num(std::exp(beta(0))) + ".";

        if (req.output_enabled("coefficients")) {
            TableOutput t_tbl;
            t_tbl.key = "coefficients";
            t_tbl.title = "Coefficients & Hazard Ratios (" + fmt_num(conf_pct, 4) + "% CI)";
            t_tbl.headers = {"Covariate", "Beta", "Std. Error", "Wald z", "p-value", "Hazard Ratio", "HR Lower", "HR Upper"};
            for (int j = 0; j < p; ++j) {
                const double b = beta(j);
                const double se = std::sqrt(std::max(0.0, cov(j, j)));
                const double wz = (se > 1e-12) ? (b / se) : kNaN;
                const double pval = std::isfinite(wz) ? (2.0 * (1.0 - st::math::normal_cdf(std::abs(wz)))) : kNaN;
                t_tbl.rows.push_back({
                    cell_str(x_cols[static_cast<size_t>(j)]->name),
                    cell_num(b),
                    cell_num(se),
                    cell_num(wz),
                    cell_num(pval),
                    cell_num(std::exp(b)),
                    cell_num(std::exp(b - z_crit * se)),
                    cell_num(std::exp(b + z_crit * se))
                });
            }
            t_tbl.footnotes.push_back("Likelihood Ratio Test: chi2(" + std::to_string(p) + ") = " +
                fmt_num(lr_chi2) + ", p = " + fmt_num(lr_p) + " (Breslow ties).");
            out.tables.push_back(std::move(t_tbl));
        }

        if (req.output_enabled("baseline")) {
            TableOutput bt;
            bt.key = "baseline";
            bt.title = "Breslow Baseline Cumulative Hazard & Survival (at Mean Covariates)";
            bt.headers = {"Time", "H0(t)", "S0(t)"};
            for (size_t k = 0; k < base_t.size(); ++k) {
                bt.rows.push_back({cell_num(base_t[k]), cell_num(base_h0[k]), cell_num(base_s0[k])});
            }
            out.tables.push_back(std::move(bt));
        }

        if (req.output_enabled("survival_plot") && !base_t.empty()) {
            PlotSpec p_spec;
            p_spec.key = "survival_plot";
            p_spec.title = "Baseline Survival Function S0(t)";
            p_spec.kind = PlotKind::Line;
            p_spec.x_label = "Time";
            p_spec.y_label = "Baseline Survival S0(t)";
            p_spec.has_y_bounds = true; p_spec.y_min = 0.0; p_spec.y_max = 1.0;
            std::vector<double> sx = {0.0};
            std::vector<double> sy = {1.0};
            for (size_t k = 0; k < base_t.size(); ++k) {
                sx.push_back(base_t[k]);
                sy.push_back(base_s0[k]);
            }
            PlotSeries s{"S0(t)", PlotKind::Line, sx, sy};
            s.show_line = true; s.show_markers = true; s.color = "#2563EB";
            p_spec.series.push_back(std::move(s));
            out.plots.push_back(std::move(p_spec));
        }

        return out;
    }
};

// -----------------------------------------------------------------------------
// 9. LIFETABLE_INT — Actuarial Interval Life Table
// -----------------------------------------------------------------------------
class LifeTableIntProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "LIFETABLE_INT",
            "Life Tables (Intervals)",
            "Describe/Survival/Life Tables (Intervals)",
            "Describe",
            "Computes an actuarial life table from grouped interval counts (failures and withdrawals) "
            "with survival S(t), Greenwood SE, and midpoint hazard rate.",
            "Life Tables (Intervals).md",
            {"life-table", "actuarial", "survival", "hazard", "greenwood"},
            {"ACTUARIAL_LIFETABLE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Upper", "Interval Upper Limit", InputKind::NumericColumn, true, "Upper endpoint of each interval"},
            {"Failures", "Failures (d_i)", InputKind::NumericColumn, true, "Number of events in each interval"},
            {"Censored", "Withdrawals / Censored (w_i)", InputKind::NumericColumn, false, "Optional censored counts"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"life_table", "Actuarial Life Table", OutputKind::Table, true, {}},
            {"survival_plot", "Survival Function S(t)", OutputKind::Plot, true, {}},
            {"hazard_plot", "Interval Hazard Rate h(t)", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto* u_col = databook.resolve_column(req.input_str("Upper"));
        const auto* d_col = databook.resolve_column(req.input_str("Failures"));
        if (!u_col || !d_col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Upper and Failures columns are required");
        }
        const std::string c_name = req.input_str("Censored");
        const st::model::Column* w_col = c_name.empty() ? nullptr : databook.resolve_column(c_name);

        std::vector<double> upper, fails, withdr;
        const size_t nrows = std::min(u_col->size(), d_col->size());
        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double u = u_col->as_double(r);
            const double d = d_col->as_double(r);
            const double w = (w_col && r < w_col->size() && std::isfinite(w_col->as_double(r)))
                ? std::max(0.0, w_col->as_double(r))
                : 0.0;
            if (!st::core::is_finite_data(u) || !st::core::is_finite_data(d)) continue;
            upper.push_back(u);
            fails.push_back(std::max(0.0, d));
            withdr.push_back(w);
        }
        const size_t k = upper.size();
        if (k < 1) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid intervals");
        }

        double n_at_risk = 0.0;
        for (size_t i = 0; i < k; ++i) n_at_risk += fails[i] + withdr[i];
        if (n_at_risk <= 0.0) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Total count must be positive");
        }

        TableOutput tbl;
        tbl.key = "life_table";
        tbl.title = "Actuarial Life Table";
        tbl.headers = {"Lower", "Upper", "At Risk", "Censored", "Eff. Size", "Failed", "q_i", "p_i", "S(t)", "SE(S)", "Hazard"};

        std::vector<double> sx = {0.0}, sy = {1.0}, hx, hy;
        double lower = 0.0;
        double s_cur = 1.0;
        double gw_sum = 0.0;
        double median_life = kNaN;

        for (size_t i = 0; i < k; ++i) {
            const double width = std::max(upper[i] - lower, 1e-12);
            const double n_eff = std::max(n_at_risk - 0.5 * withdr[i], 0.0);
            const double q = (n_eff > 0.0) ? std::clamp(fails[i] / n_eff, 0.0, 1.0) : 0.0;
            const double p = 1.0 - q;
            const double s_next = s_cur * p;
            if (n_eff > fails[i] && n_eff > 0.0) {
                gw_sum += fails[i] / (n_eff * (n_eff - fails[i]));
            }
            const double se_s = s_next * std::sqrt(gw_sum);
            const double hazard = (q < 2.0 && width > 0.0) ? (2.0 * q / (width * (1.0 + p))) : 0.0;

            if (!std::isfinite(median_life) && s_next <= 0.5 && s_cur > 0.5) {
                median_life = lower + width * (s_cur - 0.5) / std::max(s_cur - s_next, 1e-12);
            }

            tbl.rows.push_back({
                cell_num(lower), cell_num(upper[i]), cell_num(n_at_risk), cell_num(withdr[i]),
                cell_num(n_eff), cell_num(fails[i]), cell_num(q), cell_num(p),
                cell_num(s_next), cell_num(se_s), cell_num(hazard)
            });

            sx.push_back(upper[i]);
            sy.push_back(s_next);
            hx.push_back(lower + 0.5 * width);
            hy.push_back(hazard);

            n_at_risk -= (fails[i] + withdr[i]);
            s_cur = s_next;
            lower = upper[i];
        }

        ProcedureOutput out;
        out.procedure_id = "LIFETABLE_INT";
        out.title = "Actuarial Life Table (Intervals)";
        out.scalars["final_survival"] = s_cur;
        out.scalars["median_life"] = median_life;
        out.analysis_summary = "Actuarial life table across " + std::to_string(k) +
            " intervals: final survival = " + fmt_num(s_cur) +
            (std::isfinite(median_life) ? (", median life = " + fmt_num(median_life)) : "") + ".";

        if (req.output_enabled("life_table")) out.tables.push_back(std::move(tbl));
        if (req.output_enabled("survival_plot")) {
            PlotSpec p;
            p.key = "survival_plot";
            p.title = "Actuarial Survival Curve S(t)";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Survival Probability S(t)";
            p.has_y_bounds = true; p.y_min = 0.0; p.y_max = 1.0;
            PlotSeries s{"S(t)", PlotKind::Line, sx, sy};
            s.show_line = true; s.show_markers = true; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }
        if (req.output_enabled("hazard_plot")) {
            PlotSpec p;
            p.key = "hazard_plot";
            p.title = "Interval Hazard Rate h(t)";
            p.kind = PlotKind::Bar;
            p.x_label = "Interval Midpoint";
            p.y_label = "Hazard Rate";
            PlotSeries s{"Hazard", PlotKind::Bar, hx, hy};
            s.color = "#DC2626";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// 10. LIFETABLE_TIME — Exact-Time Kaplan-Meier Product-Limit Life Table
// -----------------------------------------------------------------------------
class LifeTableTimeProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "LIFETABLE_TIME",
            "Life Tables (Times)",
            "Describe/Survival/Life Tables (Times)",
            "Describe",
            "Computes the exact-time Kaplan-Meier product-limit survival curve, Greenwood SE, "
            "confidence intervals, Nelson-Aalen cumulative hazard, and median survival time.",
            "Life Tables (Times).md",
            {"kaplan-meier", "life-table", "survival", "greenwood", "nelson-aalen"},
            {"KM", "KAPLAN_MEIER"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Event / Censoring Time", InputKind::NumericColumn, true, "Observed survival/censoring times"},
            {"Censoring", "Event Indicator (1=Event, 0=Cens)", InputKind::AnyColumn, false, "Optional censoring indicator"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for Greenwood survival intervals"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Survival Summary", OutputKind::Table, true, {}},
            {"km_table", "Kaplan-Meier Life Table", OutputKind::Table, true, {}},
            {"survival_plot", "Kaplan-Meier Survival Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        auto sd_res = extract_survival_data(databook, req, "Time", "Censoring", false);
        if (!sd_res) return sd_res.error();
        const auto& sd = *sd_res;
        const size_t n = sd.time.size();
        const double conf_pct = get_confidence_pct(req);
        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * conf_pct / 100.0);

        std::vector<size_t> ord(n);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return sd.time[a] < sd.time[b]; });

        TableOutput km_tbl;
        km_tbl.key = "km_table";
        km_tbl.title = "Kaplan-Meier Product-Limit Table (" + fmt_num(conf_pct, 4) + "% CI)";
        km_tbl.headers = {"Time", "At Risk", "Events", "Censored", "S(t)", "Greenwood SE", "Lower CI", "Upper CI", "Cum. Hazard H(t)"};

        std::vector<double> sx = {0.0}, sy = {1.0}, s_lo = {1.0}, s_hi = {1.0};
        double s_cur = 1.0;
        double gw_sum = 0.0;
        double cum_h = 0.0;
        double median_surv = kNaN;
        double restricted_mean = 0.0;
        double prev_t = 0.0;

        size_t i = 0;
        while (i < n) {
            const double t_cur = sd.time[ord[i]];
            const size_t n_risk = n - i;
            size_t d_i = 0;
            size_t c_i = 0;
            while (i < n && sd.time[ord[i]] == t_cur) {
                if (sd.event[ord[i]]) ++d_i; else ++c_i;
                ++i;
            }
            if (t_cur > prev_t) {
                restricted_mean += s_cur * (t_cur - prev_t);
                prev_t = t_cur;
            }
            if (d_i > 0) {
                // Step edge before drop
                sx.push_back(t_cur); sy.push_back(s_cur);
                const double prev_se = s_cur * std::sqrt(gw_sum);
                s_lo.push_back(std::clamp(s_cur - z_crit * prev_se, 0.0, 1.0));
                s_hi.push_back(std::clamp(s_cur + z_crit * prev_se, 0.0, 1.0));

                s_cur *= (1.0 - static_cast<double>(d_i) / static_cast<double>(n_risk));
                cum_h += static_cast<double>(d_i) / static_cast<double>(n_risk);
                if (n_risk > d_i) {
                    gw_sum += static_cast<double>(d_i) / (static_cast<double>(n_risk) * static_cast<double>(n_risk - d_i));
                }
                const double se = s_cur * std::sqrt(gw_sum);
                const double lo = std::clamp(s_cur - z_crit * se, 0.0, 1.0);
                const double hi = std::clamp(s_cur + z_crit * se, 0.0, 1.0);
                if (!std::isfinite(median_surv) && s_cur <= 0.5) median_surv = t_cur;

                km_tbl.rows.push_back({
                    cell_num(t_cur), cell_int(static_cast<int64_t>(n_risk)),
                    cell_int(static_cast<int64_t>(d_i)), cell_int(static_cast<int64_t>(c_i)),
                    cell_num(s_cur), cell_num(se), cell_num(lo), cell_num(hi), cell_num(cum_h)
                });
                sx.push_back(t_cur); sy.push_back(s_cur);
                s_lo.push_back(lo); s_hi.push_back(hi);
            }
        }

        ProcedureOutput out;
        out.procedure_id = "LIFETABLE_TIME";
        out.title = "Kaplan-Meier Life Table (Exact Times)";
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["n_events"] = static_cast<double>(sd.n_events);
        out.scalars["n_censored"] = static_cast<double>(sd.n_censored);
        out.scalars["final_survival"] = s_cur;
        out.scalars["median_survival"] = median_surv;
        out.scalars["rmst"] = restricted_mean;
        out.analysis_summary = "Kaplan-Meier estimate (n=" + std::to_string(n) +
            ", events=" + std::to_string(sd.n_events) + ", censored=" + std::to_string(sd.n_censored) +
            "): final S(t) = " + fmt_num(s_cur) +
            (std::isfinite(median_surv) ? (", median = " + fmt_num(median_surv)) : "") +
            ", RMST = " + fmt_num(restricted_mean) + ".";

        if (req.output_enabled("summary")) {
            TableOutput stbl;
            stbl.key = "summary";
            stbl.title = "Survival Summary";
            stbl.headers = {"Metric", "Value"};
            stbl.rows = {
                {cell_str("Total Subjects"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Events"), cell_int(static_cast<int64_t>(sd.n_events))},
                {cell_str("Right-Censored"), cell_int(static_cast<int64_t>(sd.n_censored))},
                {cell_str("Median Survival Time"), cell_num(median_surv)},
                {cell_str("Restricted Mean Survival Time"), cell_num(restricted_mean)},
                {cell_str("Final Survival S(t_max)"), cell_num(s_cur)}
            };
            out.tables.push_back(std::move(stbl));
        }

        if (req.output_enabled("km_table")) out.tables.push_back(std::move(km_tbl));
        if (req.output_enabled("survival_plot")) {
            PlotSpec p;
            p.key = "survival_plot";
            p.title = "Kaplan-Meier Survival Function";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Survival Probability S(t)";
            p.has_y_bounds = true; p.y_min = 0.0; p.y_max = 1.0;
            PlotSeries s{"S(t)", PlotKind::Line, sx, sy};
            s.lower = s_lo; s.upper = s_hi;
            s.show_line = true; s.show_markers = false; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }
        return out;
    }
};

}  // namespace

void register_forecast_life_life(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<WeibullProcedure>());
    registry.register_procedure(std::make_shared<LifeRegProcedure>());
    registry.register_procedure(std::make_shared<CoxPhProcedure>());
    registry.register_procedure(std::make_shared<LifeTableIntProcedure>());
    registry.register_procedure(std::make_shared<LifeTableTimeProcedure>());
}

}  // namespace st::proc::detail
