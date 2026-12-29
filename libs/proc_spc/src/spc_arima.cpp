#include "spc_common.hpp"
#include "spc_distribution.hpp"

#include "st/math/optimize.hpp"
#include "st/math/timeseries.hpp"

#include <array>
#include <cmath>
#include <tuple>
#include <numbers>
#include <numeric>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// =============================================================================
// Seasonal ARIMA model, sign convention of Box and Jenkins (and of the specification):
//   phi(B) PHI(B^s) (z - mean) = theta(B) THETA(B^s) a,   z = (1-B)^d (1-B^s)^D x,
//   theta(B) = 1 - theta_1 B - ... - theta_q B^q
// The coefficients are kept in the order phi, PHI, theta, THETA.
// =============================================================================
struct ArimaOrder {
    int p{0}, d{0}, q{0};
    int sp{0}, sd{0}, sq{0};
    int season{1};
    bool constant{true};

    [[nodiscard]] std::array<int, 4> blocks() const { return {p, sp, q, sq}; }
    [[nodiscard]] int n_arma() const { return p + sp + q + sq; }
    [[nodiscard]] int n_coef() const { return n_arma() + (constant ? 1 : 0); }
    [[nodiscard]] int n_lost() const { return d + season * sd; }
    [[nodiscard]] int state_size() const { return std::max(p + season * sp, q + season * sq + 1); }
    [[nodiscard]] std::string label() const {
        const auto triple = [](int a, int b, int c) {
            return "(" + std::to_string(a) + "," + std::to_string(b) + "," + std::to_string(c) + ")";
        };
        std::string s = "ARIMA" + triple(p, d, q);
        if (sp + sd + sq > 0) s += "x" + triple(sp, sd, sq) + std::to_string(season);
        return s;
    }
};

constexpr int kMaxState = 110;
constexpr double kMaxPartial = 0.99995;  // keeps estimates inside the stationary and invertible region

// Partial autocorrelations -> coefficients of a stationary polynomial (Durbin-Levinson).
void from_partial(double* c, int count) {
    std::vector<double> prev;
    for (int k = 0; k < count; ++k) {
        prev.assign(c, c + k);
        for (int j = 0; j < k; ++j) c[j] = prev[static_cast<size_t>(j)] - c[k] * prev[static_cast<size_t>(k - 1 - j)];
    }
}

// The reverse recursion; false when a root lies on or inside the unit circle.
bool is_stationary(std::vector<double> c) {
    while (!c.empty()) {
        const size_t k = c.size() - 1;
        const double r = c[k];
        if (!(std::abs(r) < 1.0)) return false;
        std::vector<double> prev(k);
        for (size_t j = 0; j < k; ++j) prev[j] = (c[j] + r * c[k - 1 - j]) / (1.0 - r * r);
        c = std::move(prev);
    }
    return true;
}

// Coefficients c_1, c_2, ... of 1 - c_1 B - c_2 B^2 - ... = (1 - sum a_i B^i)(1 - sum b_i B^(i s)).
Eigen::VectorXd multiply_lags(const double* a, int na, const double* b, int nb, int s, Eigen::Index size) {
    Eigen::VectorXd out = Eigen::VectorXd::Zero(size);
    for (int i = 0; i < na; ++i) out(i) += a[i];
    for (int j = 0; j < nb; ++j) {
        out((j + 1) * s - 1) += b[j];
        for (int i = 0; i < na; ++i) out((j + 1) * s + i) -= a[i] * b[j];
    }
    return out;
}

struct Innovations {
    std::vector<double> value;     // z(t) minus its prediction from the past
    std::vector<double> variance;  // of value, in units of the shock variance; tends to 1
    double sum_log_variance{0.0};
    double process_variance{0.0};  // of z, in the same units
};

// Exact one-step predictions by the Kalman filter for the companion form
// state(t+1) = T state(t) + r a(t+1), z(t) = state_0(t). Starting the filter from the
// stationary distribution replaces the back-forecasting of Box and Jenkins.
Innovations filter(const ArimaOrder& o, const std::vector<double>& coef, double mean, const std::vector<double>& z) {
    const Eigen::Index m = std::max(1, o.state_size());
    const double* c = coef.data();
    const Eigen::VectorXd phi = multiply_lags(c, o.p, c + o.p, o.sp, o.season, m);
    const double* t = c + o.p + o.sp;
    Eigen::VectorXd r(m);
    r(0) = 1.0;
    if (m > 1) r.tail(m - 1) = -multiply_lags(t, o.q, t + o.q, o.sq, o.season, m - 1);

    // Stationary covariance V = T V T' + r r', by doubling the number of summed terms.
    Eigen::MatrixXd cov = r * r.transpose();
    if (o.p + o.sp == 0) {
        for (Eigen::Index i = m - 1; i-- > 0;) {
            for (Eigen::Index j = m - 1; j-- > 0;) cov(i, j) += cov(i + 1, j + 1);
        }
    } else {
        Eigen::MatrixXd power = Eigen::MatrixXd::Zero(m, m);
        power.col(0) = phi;
        for (Eigen::Index i = 0; i + 1 < m; ++i) power(i, i + 1) = 1.0;
        for (int it = 0; it < 60; ++it) {
            const Eigen::MatrixXd add = power * cov * power.transpose();
            cov += add;
            if (!(add.cwiseAbs().maxCoeff() > 1e-15 * cov.cwiseAbs().maxCoeff())) break;
            power = (power * power).eval();
        }
    }

    Innovations out;
    out.value.resize(z.size());
    out.variance.resize(z.size());
    out.process_variance = cov(0, 0);
    Eigen::VectorXd state = Eigen::VectorXd::Zero(m), gain = r;
    bool steady = false;
    for (size_t i = 0; i < z.size(); ++i) {
        const double y = z[i] - mean;
        const double f = steady ? 1.0 : cov(0, 0);
        const double v = y - state(0);
        out.value[i] = v;
        out.variance[i] = f;
        out.sum_log_variance += std::log(f);
        if (!steady) {
            gain = cov.col(0) / f;
            Eigen::MatrixXd rest = Eigen::MatrixXd::Zero(m, m);  // left after observing z(t), moved up by T
            if (m > 1) {
                rest.topLeftCorner(m - 1, m - 1) =
                    cov.bottomRightCorner(m - 1, m - 1) - f * gain.tail(m - 1) * gain.tail(m - 1).transpose();
            }
            steady = rest.cwiseAbs().maxCoeff() < 1e-13;
            cov = rest + r * r.transpose();
        }
        for (Eigen::Index j = 0; j + 1 < m; ++j) state(j) = phi(j) * y + state(j + 1) + gain(j + 1) * v;
        state(m - 1) = phi(m - 1) * y;
        if (steady) gain = r;
    }
    return out;
}

struct ArimaFit {
    std::vector<double> coef, std_error;
    double mean{0.0}, mean_se{kNaN};
    double sigma2{kNaN};  // residual sum of squares / df
    int df{0};
    double log_lik{kNaN}, aic{kNaN}, bic{kNaN};
    bool converged{false}, at_boundary{false};
};

// Exact Gaussian maximum likelihood. With sigma^2 at its maximum the likelihood is a decreasing
// function of S = sum of (v_t c)^2 / f_t, c^2 = geometric mean of f_t, so it is maximised by
// nonlinear least squares.
Result<ArimaFit> fit_arima(const ArimaOrder& o, const std::vector<double>& z, const JobContext& job) {
    const double n = static_cast<double>(z.size());
    double centre = 0.0, scale = 0.0;
    if (o.constant) {
        for (double v : z) centre += v / n;
    }
    for (double v : z) scale = std::max(scale, std::abs(v - centre));
    if (!std::isfinite(scale)) {
        return st::core::make_error(ErrorCode::InvalidArgument,
            "The model cannot be computed for these data: the values are too large.");
    }
    if (!(scale > 0.0)) {
        return st::core::make_error(ErrorCode::InsufficientData,
            "The differenced series does not vary, so no model can be fitted.");
    }
    std::vector<double> w;
    for (double v : z) w.push_back((v - centre) / scale);

    const Eigen::Index k = o.n_arma(), total = o.n_coef();
    const auto to_coef = [&](const Eigen::VectorXd& x) {
        std::vector<double> c(static_cast<size_t>(k));
        for (Eigen::Index i = 0; i < k; ++i) c[static_cast<size_t>(i)] = std::clamp(std::tanh(x(i)), -kMaxPartial, kMaxPartial);
        double* at = c.data();
        for (int count : o.blocks()) {
            from_partial(at, count);
            at += count;
        }
        return c;
    };
    const auto residuals = [&](const Eigen::VectorXd& x) {
        job.throw_if_cancelled();
        const auto run = filter(o, to_coef(x), o.constant ? x(k) : 0.0, w);
        const double c = std::exp(0.5 * run.sum_log_variance / n);
        Eigen::VectorXd e(static_cast<Eigen::Index>(w.size()));
        for (size_t i = 0; i < w.size(); ++i) e(static_cast<Eigen::Index>(i)) = run.value[i] * c / std::sqrt(run.variance[i]);
        return e;
    };

    ArimaFit fit;
    Eigen::VectorXd x = Eigen::VectorXd::Zero(total);
    st::math::OptimizeResult best;
    if (total > 0) {
        // Mixed and moving average models can have several maxima.
        std::vector<std::pair<double, double>> starts = {{0.1, 0.1}};
        if (o.q + o.sq > 0) starts.insert(starts.end(), {{0.7, 0.3}, {-0.4, 0.4}, {0.3, 1.0}, {1.2, -0.4}});
        best.fval = std::numeric_limits<double>::infinity();
        double best_s = std::numeric_limits<double>::infinity();
        for (const auto& [ar, ma] : starts) {
            Eigen::VectorXd x0 = Eigen::VectorXd::Zero(total);
            x0.head(o.p + o.sp).setConstant(ar);
            x0.segment(o.p + o.sp, o.q + o.sq).setConstant(ma);
            auto r = st::math::levenberg_marquardt(residuals, x0);
            const Eigen::VectorXd at = Eigen::Map<const Eigen::VectorXd>(r.x.data(), total);
            const double s = residuals(at).squaredNorm();
            if (s < best_s * (1.0 - 1e-9) || (!best.converged && r.converged && s <= best_s * (1.0 + 1e-9))) {
                best_s = s;
                best = std::move(r);
                x = at;
            }
        }
        if (!std::isfinite(best_s)) {
            return st::core::make_error(ErrorCode::InvalidArgument, o.label() + " could not be estimated for these data.");
        }
    }
    fit.converged = total == 0 || best.converged;
    fit.coef = to_coef(x);
    for (Eigen::Index i = 0; i < k; ++i) fit.at_boundary = fit.at_boundary || std::abs(std::tanh(x(i))) > 0.9998;
    const double mean = o.constant ? x(k) : 0.0;
    fit.mean = centre + scale * mean;
    const auto run = filter(o, fit.coef, mean, w);
    double ss = 0.0;
    for (size_t i = 0; i < w.size(); ++i) ss += run.value[i] * run.value[i] / run.variance[i];
    fit.df = static_cast<int>(w.size()) - o.n_coef();
    fit.sigma2 = ss / fit.df * scale * scale;
    fit.log_lik = -0.5 * n * (std::log(2.0 * std::numbers::pi * ss / n) + 1.0) - 0.5 * run.sum_log_variance -
                  n * std::log(scale);
    const double n_par = o.n_coef() + 1.0;  // the shock variance counts
    fit.aic = 2.0 * n_par - 2.0 * fit.log_lik;
    fit.bic = n_par * std::log(n) - 2.0 * fit.log_lik;

    fit.std_error.assign(static_cast<size_t>(k), kNaN);
    if (total > 0 && !fit.at_boundary && best.cov_unscaled.rows() == total) {
        const double mse = residuals(x).squaredNorm() / fit.df;
        Eigen::MatrixXd jac(k, k);  // of the coefficients with respect to x
        for (Eigen::Index j = 0; j < k; ++j) {
            constexpr double h = 1e-6;
            Eigen::VectorXd hi = x, lo = x;
            hi(j) += h;
            lo(j) -= h;
            const auto ch = to_coef(hi), cl = to_coef(lo);
            for (Eigen::Index i = 0; i < k; ++i) jac(i, j) = (ch[static_cast<size_t>(i)] - cl[static_cast<size_t>(i)]) / (2.0 * h);
        }
        const Eigen::MatrixXd cov = jac * best.cov_unscaled.topLeftCorner(k, k) * jac.transpose() * mse;
        for (Eigen::Index i = 0; i < k; ++i) fit.std_error[static_cast<size_t>(i)] = std::sqrt(cov(i, i));
        if (o.constant) fit.mean_se = scale * std::sqrt(best.cov_unscaled(k, k) * mse);
    }
    return fit;
}

std::vector<double> parse_coefficients(const ProcedureRequest& req, const std::string& key, int expected, OptionReader& opt) {
    std::vector<double> out;
    const std::string text = option_text(req, key);
    size_t pos = 0;
    while ((pos = text.find_first_not_of(" ,;\t", pos)) != std::string::npos) {
        const size_t end = std::min(text.find_first_of(" ,;\t", pos), text.size());
        const auto v = parse_finite_number(text.substr(pos, end - pos));
        if (!v) opt.fail("Option " + key + ": '" + text.substr(pos, end - pos) + "' is not a number.");
        out.push_back(v.value_or(0.0));
        pos = end;
    }
    if (static_cast<int>(out.size()) != expected) {
        opt.fail("Option " + key + " has " + std::to_string(out.size()) + " values, but the model has " +
                 std::to_string(expected) + " such terms.");
        out.assign(static_cast<size_t>(expected), 0.0);
    }
    return out;
}

// What is charted: one individual value or one subgroup mean per point.
struct ChartData {
    OrderedSeries series;            // values, or subgroup means
    std::vector<double> range;       // grouped data only
    std::vector<int> size;
    std::vector<double> individuals; // for the long-term standard deviation
    std::vector<std::vector<double>> groups;  // values per subgroup, when they are known
    size_t source_rows{0};
    std::vector<std::string> notes;
};

// Data on the scale on which the model is fitted: transformed, or converted to normal scores of a
// fitted distribution. Both conversions are increasing.
struct ChartScale {
    std::optional<Transformation> transformation;
    std::optional<SpcDistribution> distribution;

    [[nodiscard]] bool active() const { return transformation || distribution; }
    [[nodiscard]] double to_model(double x) const {
        if (distribution) return distribution->z_score(x);
        return transformation ? transformation->apply(x) : x;
    }
    [[nodiscard]] double to_data(double y) const {
        if (distribution) return distribution->from_z(y);
        return transformation ? transformation->inverse(y) : y;
    }
};

Result<ChartData> read_chart_data(const DataBook& db, const ProcedureRequest& req, int subgroup_size) {
    ChartData d;
    auto r_col = optional_column(db, req, "Ranges");
    if (!r_col) return r_col.error();
    auto n_col = optional_column(db, req, "Sizes");
    if (!n_col) return n_col.error();
    const auto add = [&](std::string label, double mean, double range, int n) {
        d.series.values.push_back(mean);
        d.series.labels.push_back(std::move(label));
        d.series.follows_gap.push_back(false);
        d.series.row_number.push_back(static_cast<double>(d.series.values.size()));
        d.range.push_back(range);
        d.size.push_back(n);
    };
    if (*r_col || *n_col) {
        if (!(*r_col && *n_col) || req.input_list("Data").size() != 1) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Subgroup statistics need one Data column of means, a Ranges column and a Sizes column.");
        }
        auto m_col = require_column(db, req, "Data");
        if (!m_col) return m_col.error();
        auto l_col = optional_column(db, req, "Subgroup");
        if (!l_col) return l_col.error();
        const size_t rows = std::min({(*m_col)->size(), (*r_col)->size(), (*n_col)->size()});
        for (size_t r = 0; r < rows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double mean = (*m_col)->as_double(r), range = (*r_col)->as_double(r), n = (*n_col)->as_double(r);
            if (!st::core::is_finite_data(mean) || !st::core::is_finite_data(range) || !st::core::is_finite_data(n)) continue;
            if (range < 0.0 || n < 2.0 || n > 1000.0 || n != std::floor(n)) {
                return st::core::make_error(ErrorCode::InvalidArgument, "Row " + std::to_string(r + 1) +
                    ": the range must not be negative and the size must be a whole number from 2 to 1000.");
            }
            const bool named = *l_col && r < (*l_col)->size() && !(*l_col)->is_missing(r);
            add(named ? (*l_col)->as_string(r) : std::to_string(r + 1), mean, range, static_cast<int>(n));
        }
        return d;
    }
    if (req.input_list("Data").size() > 1 || subgroup_size > 1 || !req.input_str("Subgroup").empty()) {
        auto sg = extract_subgroups(db, req, "Data", "Subgroup", 1);
        if (!sg) return sg.error();
        d.notes = sg->notes;
        for (const auto& g : sg->groups) {
            d.groups.push_back(g.values);
            const auto s = st::math::compute_summary_stats(g.values);
            add(g.label, s.mean, s.range, static_cast<int>(g.values.size()));
            d.individuals.insert(d.individuals.end(), g.values.begin(), g.values.end());
        }
        return d;
    }
    auto col = require_column(db, req, "Data");
    if (!col) return col.error();
    d.series = extract_series(**col, req);
    d.individuals = d.series.values;
    d.source_rows = (*col)->size();
    if (std::find(d.series.follows_gap.begin(), d.series.follows_gap.end(), true) != d.series.follows_gap.end()) {
        d.notes.push_back("The series contains missing or excluded rows; the values around each gap were joined.");
    }
    return d;
}

PlotSpec correlation_plot(const std::string& key, const std::string& title, const std::string& y_label,
                          const std::vector<double>& r, const std::vector<double>& limit) {
    PlotSpec plot;
    plot.key = key;
    plot.title = title;
    plot.kind = PlotKind::Bar;
    plot.x_label = "Lag";
    plot.y_label = y_label;
    PlotSeries bars, upper, lower;
    bars.name = y_label;
    bars.kind = PlotKind::Bar;
    upper.name = "Upper Limit";
    lower.name = "Lower Limit";
    for (auto* s : {&upper, &lower}) {
        s->kind = PlotKind::Line;
        s->color = "#DC2626";
        s->show_line = true;
        s->show_markers = false;
    }
    for (size_t lag = 1; lag < r.size(); ++lag) {
        for (auto* s : {&bars, &upper, &lower}) s->x.push_back(static_cast<double>(lag));
        bars.y.push_back(r[lag]);
        upper.y.push_back(limit[lag]);
        lower.y.push_back(-limit[lag]);
    }
    plot.series = {std::move(bars), std::move(upper), std::move(lower)};
    return plot;
}

// =============================================================================
// ARIMACHART — control charts for autocorrelated data around a (seasonal) ARIMA model
// =============================================================================
class ArimaChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ARIMACHART", "ARIMA Control Chart",
            "SPC/Control Charts/Special/ARIMA Chart", "SPC",
            "Fits a (seasonal) ARIMA model to autocorrelated process data and charts the residuals or the data around it, with a dispersion chart.",
            "ARIMA Charts.md",
            {"spc", "arima", "autocorrelated", "residuals", "seasonal"},
            {"ARIMA_SPC"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Time Series", InputKind::NumericColumnList, true,
             "Autocorrelated process observations in one column, or several columns with one subgroup per row.", ""},
            {"Subgroup", "Subgroup ID Column", InputKind::AnyColumn, false,
             "Optional column identifying the subgroups of single-column data.", ""},
            {"Ranges", "Subgroup Ranges Column", InputKind::NumericColumn, false,
             "For subgroup statistics computed elsewhere: Data then holds the subgroup means.", ""},
            {"Sizes", "Subgroup Sizes Column", InputKind::NumericColumn, false,
             "Subgroup sizes that belong to the means and ranges.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        const auto text = [](const char* key, const char* label, const char* help) {
            return OptionSpec{key, label, OptionKind::String, "", 0.0, 0.0, false, {}, help};
        };
        return {
            {"OrderP", "AR Order (p)", OptionKind::Int, 1, 0.0, 10.0, true, {}, "Autoregressive order p."},
            {"DiffOrder", "Differencing Order (d)", OptionKind::Int, 0, 0.0, 2.0, true, {}, "Number of regular differences."},
            {"OrderQ", "MA Order (q)", OptionKind::Int, 0, 0.0, 10.0, true, {},
             "Moving average order q. The terms are subtracted: z = ... + a(t) - theta1 a(t-1) - ..."},
            {"SeasonalP", "Seasonal AR Order (P)", OptionKind::Int, 0, 0.0, 2.0, true, {}, "Seasonal autoregressive order."},
            {"SeasonalD", "Seasonal Differencing (D)", OptionKind::Int, 0, 0.0, 2.0, true, {}, "Number of seasonal differences."},
            {"SeasonalQ", "Seasonal MA Order (Q)", OptionKind::Int, 0, 0.0, 2.0, true, {}, "Seasonal moving average order."},
            {"SeasonLength", "Season Length (s)", OptionKind::Int, 12, 2.0, 1000.0, true, {}, "Used only when a seasonal order is above 0."},
            {"IncludeConstant", "Include Constant Term", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Can only be removed when the series is differenced."},
            {"ChartType", "Chart Type", OptionKind::Enum, "Residuals", 0.0, 0.0, false,
             {"LongTerm", "OneStep", "Residuals", "NormalizedResiduals"},
             "LongTerm: data around the process mean. OneStep: data around the one-step predictions."},
            {"SigmaSource", "Estimate Sigma From", OptionKind::Enum, "MSE", 0.0, 0.0, false, {"MSE", "Range"},
             "Standard deviation of the shocks: model mean squared error, or the moving ranges of the residuals (average range for grouped data)."},
            {"SubgroupSize", "Subgroup Size", OptionKind::Int, 1, 1.0, 100.0, true, {},
             "1 for individual observations; m when each m consecutive rows form a subgroup."},
            {"SigmaMultiplier", "Sigma Multiplier (k)", OptionKind::Double, 3.0, 1.0, 6.0, true, {}, "Control limit multiplier."},
            {"StudyType", "Type of Study", OptionKind::Enum, "Initial", 0.0, 0.0, false, {"Initial", "Standard"},
             "Standard: limits from the established values below instead of the current data."},
            text("StandardMean", "Standard Mean", "Process mean, or the mean of the differenced series when differencing is used."),
            text("StandardSigma", "Standard Sigma", "Process standard deviation, or that of the differenced series."),
            text("StandardAR", "Standard AR Coefficients", "p values separated by commas."),
            text("StandardMA", "Standard MA Coefficients", "q values separated by commas."),
            text("StandardSAR", "Standard Seasonal AR Coefficients", "P values separated by commas."),
            text("StandardSMA", "Standard Seasonal MA Coefficients", "Q values separated by commas."),
            text("LSL", "Lower Spec Limit (optional)", "For the capability indices."),
            text("USL", "Upper Spec Limit (optional)", "For the capability indices."),
            text("Target", "Target / Nominal (optional)", "For the capability indices."),
            {"RunsRules", "Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Evaluate runs rules 2-5. Not applied to data charts, whose points are autocorrelated."},
            extended_runs_option(),
            text("UpperMultiplier", "Upper Limit Multiplier", "Separate multiple of sigma for the upper limit of the ARIMA chart; 0 for no limit. Blank: k."),
            text("LowerMultiplier", "Lower Limit Multiplier", "Separate multiple of sigma for the lower limit of the ARIMA chart; 0 for no limit. Blank: k."),
            text("DispersionUpperMultiplier", "Dispersion Chart: Upper Multiplier", "As above, for the MR(2) or range chart."),
            text("DispersionLowerMultiplier", "Dispersion Chart: Lower Multiplier", "As above, for the MR(2) or range chart."),
            {"OuterWarningLimits", "Outer Warning Limits (sigma)", OptionKind::Double, 0.0, 0.0, 10.0, true, {}, "Usually 2; 0 for none."},
            {"InnerWarningLimits", "Inner Warning Limits (sigma)", OptionKind::Double, 0.0, 0.0, 10.0, true, {}, "Usually 1; 0 for none."},
            {"MovingAverageOrder", "Moving Average Order", OptionKind::Int, 0, 0.0, 100.0, true, {}, "Adds the average of the latest points, usually 9; 0 for none."},
            {"EwmaLambda", "EWMA Lambda", OptionKind::Double, 0.0, 0.0, 1.0, true, {}, "Adds an exponentially weighted moving average, usually 0.2; 0 for none."},
            {"ShowSpecLimits", "Show Specification Limits", OptionKind::Bool, false, 0.0, 0.0, false, {}, "On charts of the data."},
            {"DataTransformation", "Data Transformation", OptionKind::Enum, "None", 0.0, 0.0, false, kTransformations,
             "Applied to the observations before the model is fitted. Charts of the data are shown in the original units."},
            {"Power", "Power", OptionKind::Double, 0.5, -10.0, 10.0, true, {},
             "Used when DataTransformation = Power. For a negative power the sign is reversed, which keeps the order of the data."},
            {"Distribution", "Distribution", OptionKind::Enum, "Normal", 0.0, 0.0, false, spc_distribution_names(),
             "For another distribution than the normal, the observations are first converted to equivalent normal Z-scores."},
            {"DistributionParameters", "Fixed Distribution Parameters", OptionKind::String, "", 0.0, 0.0, false, {},
             "For a non-normal distribution: known values, required for a study to standard. Blank: estimated."},
            text("LowerThreshold", "Lower Threshold", "Lower end of the distributions of positive data, and of the data before a transformation. Blank: 0."),
            {"Lags", "Number of Lags", OptionKind::Int, 20, 1.0, 1000.0, true, {}, "Residual autocorrelations shown."},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {},
             "For the limits of the residual autocorrelations."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Model Summary", OutputKind::Table, true, {}},
            {"model", "ARIMA Model Coefficients", OutputKind::Table, true, {}},
            {"plot", "ARIMA Control Chart", OutputKind::Plot, true, {}},
            {"violations", "Out-of-Control Signals", OutputKind::Table, true, {}},
            {"mr_plot", "Dispersion Chart (MR or R)", OutputKind::Plot, true, {}},
            {"mr_violations", "Dispersion Chart Signals", OutputKind::Table, true, {}},
            {"table", "ARIMA Chart Report", OutputKind::Table, true, {}},
            {"acf", "Residual Autocorrelations", OutputKind::Plot, true, {}},
            {"pacf", "Residual Partial Autocorrelations", OutputKind::Plot, true, {}},
            {"capability", "Capability Indices (with specification limits)", OutputKind::Table, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"residuals", "Residuals", "ARIMA_RESID", "One-step prediction errors"},
            {"predicted", "One-step predictions", "ARIMA_PRED", "Expected value given all earlier data"}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        ArimaOrder o;
        o.p = opt.integer("OrderP", 1, 0, 10);
        o.d = opt.integer("DiffOrder", 0, 0, 2);
        o.q = opt.integer("OrderQ", 0, 0, 10);
        o.sp = opt.integer("SeasonalP", 0, 0, 2);
        o.sd = opt.integer("SeasonalD", 0, 0, 2);
        o.sq = opt.integer("SeasonalQ", 0, 0, 2);
        o.season = opt.integer("SeasonLength", 12, 2, 1000);
        if (o.sp + o.sd + o.sq == 0) o.season = 1;
        o.constant = opt.flag("IncludeConstant", true);
        const std::string type = opt.choice("ChartType", "Residuals", {"LongTerm", "OneStep", "Residuals", "NormalizedResiduals"});
        const bool from_range = opt.choice("SigmaSource", "MSE", {"MSE", "Range"}) == "Range";
        const int subgroup_size = opt.integer("SubgroupSize", 1, 1, 100);
        const double k_sig = opt.number("SigmaMultiplier", 3.0, 1.0, 6.0);
        const bool standard = opt.choice("StudyType", "Initial", {"Initial", "Standard"}) == "Standard";
        const auto lsl = opt.optional("LSL");
        const auto usl = opt.optional("USL");
        const auto target = opt.optional("Target");
        RunsOptions rules = read_runs_options(opt);
        const int max_lag = opt.integer("Lags", 20, 1, 1000);
        const double conf = opt.number("Confidence", 95.0, 50.0, 99.99);
        const bool stationary = o.n_lost() == 0;
        const bool residual_chart = type == "Residuals" || type == "NormalizedResiduals";
        if (!residual_chart) rules = RunsOptions(false);
        if (!o.constant && stationary) opt.fail("The constant term can only be removed when the series is differenced.");
        if (type == "LongTerm" && !stationary) {
            opt.fail("A differenced series has no fixed mean, so long-term limits do not exist. Use one-step limits or a residual chart.");
        }
        if (lsl && usl && *usl <= *lsl) opt.fail("USL must be greater than LSL.");
        const auto multiplier = [&](const char* key) {
            const auto v = opt.optional(key);
            if (v && !(*v >= 0.0 && *v <= 10.0)) opt.fail(std::string("Option ") + key + " must be between 0 and 10.");
            return v.value_or(k_sig);
        };
        const double k_up = multiplier("UpperMultiplier"), k_low = multiplier("LowerMultiplier");
        const double d_up = multiplier("DispersionUpperMultiplier"), d_low = multiplier("DispersionLowerMultiplier");
        const double outer = opt.number("OuterWarningLimits", 0.0, 0.0, 10.0), inner = opt.number("InnerWarningLimits", 0.0, 0.0, 10.0);
        const int ma_order = opt.integer("MovingAverageOrder", 0, 0, 100);
        const double lambda = opt.number("EwmaLambda", 0.0, 0.0, 1.0);
        const bool show_specs = opt.flag("ShowSpecLimits", false);
        const std::string transform = opt.choice("DataTransformation", "None", kTransformations);
        const double power = opt.number("Power", 0.5, -10.0, 10.0);
        const SpcDist dist = spc_distribution_from_name(opt.choice("Distribution", "Normal", spc_distribution_names()));
        const std::string dist_text = option_text(req, "DistributionParameters");
        const bool fixed_dist = dist_text.find_first_not_of(" ,;\t") != std::string::npos;
        const double threshold = opt.optional("LowerThreshold").value_or(0.0);
        std::vector<double> dist_params;
        if (dist == SpcDist::Normal) {
            if (fixed_dist) opt.fail("For normal data use StandardMean and StandardSigma instead of DistributionParameters.");
        } else {
            if (transform != "None") opt.fail("Choose either a transformation or a non-normal distribution, not both.");
            if (fixed_dist) dist_params = parse_distribution_params("DistributionParameters", dist_text, dist, opt);
            if (standard && !fixed_dist) opt.fail("A study to standard with a non-normal distribution needs DistributionParameters.");
        }
        if (standard && transform == "BoxCox") opt.fail("A study to standard needs a fixed power: use DataTransformation = Power.");
        if (o.state_size() > kMaxState) {
            opt.fail("Seasonal AR or MA terms are not available for a season length of " + std::to_string(o.season) +
                     "; use seasonal differencing only.");
        }

        ArimaFit fit;
        double standard_sigma = 0.0;
        if (standard) {
            // Normal scores of the established distribution have mean 0 and standard deviation 1.
            const bool scores = dist != SpcDist::Normal && stationary;
            fit.mean = o.constant && !scores ? opt.required("StandardMean", "The standard mean") : 0.0;
            standard_sigma = scores ? 1.0 : opt.required("StandardSigma", "The standard sigma");
            if (!(standard_sigma > 0.0)) opt.fail("Option StandardSigma must be greater than 0.");
            const std::array<const char*, 4> keys = {"StandardAR", "StandardSAR", "StandardMA", "StandardSMA"};
            for (size_t b = 0; b < keys.size(); ++b) {
                const auto c = parse_coefficients(req, keys[b], o.blocks()[b], opt);
                if (!is_stationary(c)) {
                    opt.fail(std::string(keys[b]) + ": the coefficients do not describe a stationary and invertible model.");
                }
                fit.coef.insert(fit.coef.end(), c.begin(), c.end());
            }
        }
        if (opt.failed()) return opt.error();

        auto data = read_chart_data(db, req, subgroup_size);
        if (!data) return data.error();
        const bool grouped = !data->size.empty();
        auto scaled = make_scale(*data, transform, power, threshold, dist, dist_params, {lsl, usl, target});
        if (!scaled) return scaled.error();
        const ChartScale& scale = *scaled;
        const std::vector<double> original = data->series.values;
        if (scale.active()) {
            if (const auto done = rescale(*data, scale); !done) return done.error();
        }
        const auto& x = data->series.values;
        const size_t lost = static_cast<size_t>(o.n_lost());
        if (x.size() < lost + static_cast<size_t>(standard ? 2 : o.n_coef() + 4)) {
            return st::core::make_error(ErrorCode::InsufficientData, "Insufficient data for the " + o.label() + " model.");
        }
        if (std::all_of(x.begin(), x.end(), [&](double v) { return v == x.front(); })) {
            return st::core::make_error(ErrorCode::InsufficientData, "The series is constant, so no model can be fitted.");
        }
        std::vector<double> z = x;
        if (o.d > 0) z = st::math::difference(z, o.d, 0);
        if (o.sd > 0) z = st::math::difference(z, o.sd, o.season);
        const size_t n = z.size();
        double magnitude = 0.0;
        for (double v : x) magnitude = std::max(magnitude, std::abs(v));

        if (!standard) {
            auto fitted = fit_arima(o, z, job);
            if (!fitted) return fitted.error();
            fit = std::move(*fitted);
            if (!std::isfinite(fit.sigma2) || !std::isfinite(fit.aic)) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "The model cannot be computed for these data: the values are too large.");
            }
            if (!(std::sqrt(fit.sigma2) > 1e-10 * magnitude)) {
                return st::core::make_error(ErrorCode::InsufficientData,
                    "The model fits the series exactly, so residual sigma cannot be estimated.");
            }
        }

        // Residuals are the one-step prediction errors. In the first periods, where the past is
        // unknown, they are divided by their larger relative standard deviation `spread`.
        const auto run = filter(o, fit.coef, fit.mean, z);
        OrderedSeries pts;
        std::vector<double> resid(n), spread(n), predicted(n), observed(n);
        std::vector<int> sizes(n, 1);
        for (size_t i = 0; i < n; ++i) {
            const size_t s = i + lost;
            spread[i] = std::sqrt(run.variance[i]);
            resid[i] = run.value[i] / spread[i];
            observed[i] = x[s];
            predicted[i] = x[s] - run.value[i];
            pts.row_number.push_back(data->series.row_number[s]);
            pts.labels.push_back(data->series.labels[s]);
            pts.follows_gap.push_back(i > 0 && data->series.follows_gap[s]);
            if (grouped) sizes[i] = data->size[s];
        }

        // Dispersion: moving ranges of the residuals, or the subgroup ranges.
        const double gamma = std::sqrt(run.process_variance);  // process sigma / shock sigma
        std::vector<double> disp, disp_x, cl, sd;
        std::vector<std::string> disp_labels;
        double within = 0.0;  // process sigma within subgroups
        if (grouped) {
            for (size_t i = 0; i < x.size(); ++i) within += data->range[i] / const_d2(data->size[i]) / static_cast<double>(x.size());
            disp = data->range;
            disp_x = data->series.row_number;
            disp_labels = data->series.labels;
            for (int m : data->size) {
                cl.push_back(const_d2(m) * within);
                sd.push_back(const_d3(m) * within);
            }
        } else {
            const auto moving = pts.moving_ranges_of(resid);
            disp = moving.ranges;
            for (size_t e : moving.ends) {
                disp_x.push_back(pts.row_number[e]);
                disp_labels.push_back(pts.labels[e]);
            }
        }
        const double mean_mr = grouped || disp.empty() ? kNaN : std::accumulate(disp.begin(), disp.end(), 0.0) / static_cast<double>(disp.size());

        double shock = 0.0;            // standard deviation of the shocks
        std::vector<double> sigma(n);  // the same per point; differs when subgroup sizes do
        if (standard) shock = standard_sigma / gamma;
        else if (!from_range) shock = std::sqrt(fit.sigma2);
        else if (!grouped) shock = mean_mr / const_d2(2);
        std::fill(sigma.begin(), sigma.end(), shock);
        if (!standard && from_range && grouped) {
            for (size_t i = 0; i < n; ++i) sigma[i] = within / std::sqrt(static_cast<double>(sizes[i]));
            shock = std::accumulate(sigma.begin(), sigma.end(), 0.0) / static_cast<double>(n);
        }
        if (!(shock > 1e-10 * magnitude)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "The ranges show no variation, so sigma cannot be estimated from them. Use the model mean squared error.");
        }
        if (!grouped) {
            cl.assign(disp.size(), const_d2(2) * shock);
            sd.assign(disp.size(), const_d3(2) * shock);
        }
        std::vector<double> d_lcl, d_ucl;
        for (size_t i = 0; i < disp.size(); ++i) {
            d_lcl.push_back(d_low > 0.0 ? std::max(0.0, cl[i] - d_low * sd[i]) : kNaN);
            d_ucl.push_back(d_up > 0.0 ? cl[i] + d_up * sd[i] : kNaN);
        }

        // The ARIMA chart itself.
        std::vector<double> y(n), centre(n, 0.0), unit(n);
        for (size_t i = 0; i < n; ++i) {
            unit[i] = sigma[i];
            if (type == "LongTerm") {
                y[i] = observed[i];
                centre[i] = fit.mean;
                unit[i] = gamma * sigma[i];
            } else if (type == "OneStep") {
                y[i] = observed[i];
                centre[i] = predicted[i];
                unit[i] = spread[i] * sigma[i];
            } else if (type == "NormalizedResiduals") {
                y[i] = resid[i] / sigma[i];
                unit[i] = 1.0;
            } else {
                y[i] = resid[i];
            }
        }
        std::vector<double> lcl(n), ucl(n);
        for (size_t i = 0; i < n; ++i) {
            lcl[i] = k_low > 0.0 ? centre[i] - k_low * unit[i] : kNaN;
            ucl[i] = k_up > 0.0 ? centre[i] + k_up * unit[i] : kNaN;
        }
        const auto runs = k_low == k_up && k_up > 0.0 ? check_runs_rules(y, centre, unit, k_up, rules)
                                                      : check_limits_and_runs(y, centre, lcl, ucl, rules, unit);
        // Overlays, on the scale of the model
        std::vector<std::pair<std::string, std::vector<double>>> overlays;
        for (const auto& [name, k] : {std::pair{"Outer Warning Limit", outer}, std::pair{"Inner Warning Limit", inner}}) {
            if (k <= 0.0) continue;
            for (const double side : {-1.0, 1.0}) {
                std::vector<double> v;
                for (size_t i = 0; i < n; ++i) v.push_back(centre[i] + side * k * unit[i]);
                overlays.emplace_back(std::string(side < 0.0 ? "Lower " : "Upper ") + name + " (" + fmt_num(k) + " sigma)", std::move(v));
            }
        }
        const size_t n_warning = overlays.size();
        if (ma_order > 0) {
            std::vector<double> v;
            for (size_t i = 0; i < n; ++i) {
                const size_t from = i + 1 > static_cast<size_t>(ma_order) ? i + 1 - static_cast<size_t>(ma_order) : 0;
                v.push_back(std::accumulate(y.begin() + static_cast<std::ptrdiff_t>(from), y.begin() + static_cast<std::ptrdiff_t>(i) + 1, 0.0) /
                            static_cast<double>(i + 1 - from));
            }
            overlays.emplace_back("Moving Average (" + std::to_string(ma_order) + ")", std::move(v));
        }
        if (lambda > 0.0) {
            std::vector<double> v;
            for (size_t i = 0; i < n; ++i) v.push_back(lambda * y[i] + (1.0 - lambda) * (i ? v.back() : centre[i]));
            overlays.emplace_back("EWMA (" + fmt_num(lambda) + ")", std::move(v));
        }
        // Charts of the data go back to the original units; limits are then not symmetric.
        if (scale.active() && !residual_chart) {
            for (auto* v : {&y, &centre, &lcl, &ucl}) for (double& a : *v) a = scale.to_data(a);
            for (auto& [name, v] : overlays) for (double& a : v) a = scale.to_data(a);
            if (!grouped) for (size_t i = 0; i < n; ++i) y[i] = original[i + lost];
        }
        RunsOptions disp_rules = read_runs_options(opt);
        const auto d_runs = check_limits_and_runs(disp, cl, d_lcl, d_ucl, disp_rules, sd);

        ProcedureOutput out;
        out.procedure_id = "ARIMACHART";
        out.title = "ARIMA Control Chart";
        out.warnings = data->notes;
        if (!standard && fit.at_boundary) {
            out.warnings.push_back("A model root lies practically on the unit circle, so standard errors are not available. "
                                   "The series may be over-differenced, or a lower order may be enough.");
        } else if (!standard && !fit.converged) {
            out.warnings.push_back("The coefficients did not converge fully. The model may have redundant terms; try a lower order.");
        }
        out.scalars["ar_p"] = o.p;
        out.scalars["diff_d"] = o.d;
        out.scalars["ma_q"] = o.q;
        out.scalars["sigma_residual"] = shock;
        out.scalars["ooc_count"] = static_cast<double>(runs.ooc_indices.size());
        out.scalars["ooc_dispersion"] = static_cast<double>(d_runs.ooc_indices.size());
        const std::string status = alert_status_from_runs(runs), d_status = alert_status_from_runs(d_runs);
        out.alert_status = (status == "alert" || d_status == "alert") ? "alert" : (status == "ok" ? d_status : status);
        out.analysis_summary = o.label() + (standard ? " control to standard" : "") + ": sigma_e=" + fmt_num(shock);

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Model", o.label()},
            {grouped ? "Subgroups" : "Observations", static_cast<int64_t>(x.size())},
            {"Residual Count", static_cast<int64_t>(n)},
            {"Residual Std Dev", shock}
        };
        if (scale.transformation) {
            out.scalars["power"] = scale.transformation->power;
            kv.push_back({"Transformation", scale.transformation->describe()});
        }
        if (scale.distribution) {
            kv.push_back({"Distribution", std::string(spc_distribution_info(dist).name) + (fixed_dist ? " (fixed)" : "")});
            kv.push_back({"Distribution Parameters", scale.distribution->describe()});
        }
        if (!standard) {
            out.scalars["aic"] = fit.aic;
            out.scalars["bic"] = fit.bic;
            out.scalars["log_likelihood"] = fit.log_lik;
            out.scalars["sigma_mse"] = std::sqrt(fit.sigma2);
            out.analysis_summary += ", AIC=" + fmt_num(fit.aic);
            kv.push_back({"White Noise Variance (MSE)", fit.sigma2});
            kv.push_back({"Degrees of Freedom", static_cast<int64_t>(fit.df)});
            kv.push_back({"Log Likelihood", fit.log_lik});
            kv.push_back({"AIC", fit.aic});
            kv.push_back({"BIC", fit.bic});
        }
        out.analysis_summary += ".";
        if (std::isfinite(mean_mr)) {
            out.scalars["mean_residual_mr"] = mean_mr;
            kv.push_back({"Mean Residual MR(2)", mean_mr});
        }
        if (grouped) kv.push_back({"Within-Subgroup Sigma", within});
        if (stationary) {
            out.scalars["process_mean"] = fit.mean;
            out.scalars["process_sigma"] = gamma * shock;
            kv.push_back({"Process Mean", fit.mean});
            kv.push_back({grouped ? "Sigma of Subgroup Means" : "Process Sigma", gamma * shock});
        }
        if (stationary && scale.active()) {
            out.scalars["process_centre"] = scale.to_data(fit.mean);
            kv.push_back({"Process Center (original units)", scale.to_data(fit.mean)});
        }
        const auto constant_limits = [](const std::vector<double>& v) {
            if (std::none_of(v.begin(), v.end(), [](double a) { return std::isfinite(a); })) return true;
            if (std::any_of(v.begin(), v.end(), [](double a) { return std::isnan(a); })) return false;
            const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
            return *hi - *lo <= 1e-12 * std::max(std::abs(*lo), std::abs(*hi));
        };
        if (constant_limits(lcl) && constant_limits(ucl)) {
            for (const auto& [name, key, v] : {std::tuple{"LCL", "lcl", lcl[0]}, std::tuple{"UCL", "ucl", ucl[0]}}) {
                if (std::isfinite(v)) out.scalars[key] = v;
                kv.push_back({name, std::isfinite(v) ? CellValue{v} : CellValue{std::string("none")}});
            }
        } else {
            const auto shown = [](double v) { return std::isfinite(v) ? CellValue{v} : CellValue{std::string("none")}; };
            kv.push_back({"LCL (last point)", shown(lcl.back())});
            kv.push_back({"UCL (last point)", shown(ucl.back())});
        }
        if (!disp.empty()) {
            if (d_up > 0.0) out.scalars["dispersion_ucl"] = d_ucl.back();
            if (d_up > 0.0) kv.push_back({grouped ? "Range Chart UCL (last subgroup)" : "MR(2) Chart UCL", d_ucl.back()});
        }
        kv.push_back({"OOC Points", static_cast<int64_t>(runs.ooc_indices.size())});
        kv.push_back({grouped ? "OOC Ranges" : "OOC Moving Ranges", static_cast<int64_t>(d_runs.ooc_indices.size())});
        out.tables.push_back(make_kv_table("summary", "ARIMA Chart Summary", kv, out.analysis_summary));
        if (scale.active()) {
            out.tables.back().footnotes.push_back(std::string("The model is fitted to the ") + (scale.distribution ? "normal scores" : "transformed values") +
                ". Residuals and the dispersion chart stay on that scale; charts of the data show the original units.");
            if (grouped) out.tables.back().footnotes.push_back("Subgroup means are means of the rescaled values, converted back.");
        }
        out.tables.push_back(coefficient_table(o, fit, standard));

        const std::string axis = grouped ? "Subgroup" : "Observation";
        const std::string y_label = residual_chart ? (type == "Residuals" ? "Residual" : "Normalized Residual")
                                                   : (grouped ? "Subgroup Mean" : "Value");
        const std::string title = type == "LongTerm" ? "ARIMA Chart with Long-Term Limits"
                                : type == "OneStep" ? "ARIMA Chart with One-Step Limits"
                                                    : "Forecast Error (Residual) Control Chart";
        out.plots.push_back(make_control_chart_plot("plot", title, axis, y_label, pts.row_number, y, lcl, centre, ucl,
                                                    runs.ooc_indices, y_label));
        for (size_t i = 0; i < overlays.size(); ++i) {
            PlotSeries s;
            s.name = overlays[i].first;
            s.kind = PlotKind::Line;
            s.color = i < n_warning ? "#F59E0B" : (s.name.starts_with("Moving") ? "#7C3AED" : "#0D9488");
            s.line_style = i < n_warning ? "dot" : "solid";
            s.show_line = true;
            s.show_markers = false;
            for (size_t j = 0; j < n; ++j) {
                if (!std::isfinite(overlays[i].second[j])) continue;
                s.x.push_back(pts.row_number[j]);
                s.y.push_back(overlays[i].second[j]);
            }
            out.plots.back().series.push_back(std::move(s));
        }
        if (show_specs && !residual_chart) {
            for (const auto& [name, v] : {std::pair{"LSL", lsl}, std::pair{"Target", target}, std::pair{"USL", usl}}) {
                if (v) out.plots.back().ref_lines.push_back({true, *v, std::string(name) + " = " + fmt_num(*v), "#16A34A", "solid"});
            }
        }
        out.tables.push_back(make_violations_table("violations", residual_chart ? "Residual Signals" : "ARIMA Chart Signals",
                                                   y, runs, pts.labels));
        if (!residual_chart) {
            out.tables.back().footnotes.push_back("Runs rules are only applied to residual charts, because the data themselves are autocorrelated.");
        }
        if (!disp.empty()) {
            out.plots.push_back(make_control_chart_plot("mr_plot", grouped ? "Range Chart" : "MR(2) Chart of the Residuals", axis,
                                                        grouped ? "Range" : "MR(2)", disp_x, disp, d_lcl, cl, d_ucl,
                                                        d_runs.ooc_indices, grouped ? "Range" : "MR(2)"));
            out.tables.push_back(make_violations_table("mr_violations", grouped ? "Range Chart Signals" : "MR(2) Chart Signals",
                                                       disp, d_runs, disp_labels));
        }
        out.tables.push_back(make_chart_points_table("table", "ARIMA Chart Report", y_label, pts.labels, sizes, y, lcl, centre, ucl, runs));

        const int lags = std::min(max_lag, static_cast<int>(n) - 1);
        const auto acf = st::math::autocorrelation(resid, lags);
        const auto pacf = st::math::partial_autocorrelation(acf);
        const double z_conf = st::math::normal_quantile(0.5 + conf / 200.0) / std::sqrt(static_cast<double>(n));
        std::vector<double> limit(acf.size(), z_conf);
        double sum = 0.0;
        for (size_t lag = 1; lag < acf.size(); ++lag) {
            limit[lag] = z_conf * std::sqrt(1.0 + 2.0 * sum);  // Bartlett
            sum += acf[lag] * acf[lag];
        }
        out.plots.push_back(correlation_plot("acf", "Residual Autocorrelations", "Autocorrelation", acf, limit));
        out.plots.push_back(correlation_plot("pacf", "Residual Partial Autocorrelations", "Partial Autocorrelation", pacf,
                                             std::vector<double>(pacf.size(), z_conf)));

        if (lsl || usl) {
            if (stationary && !grouped) {
                const double long_term = st::math::compute_summary_stats(data->individuals).stddev;
                const auto on_scale = [&](const std::optional<double>& v) { return v ? std::optional<double>(scale.to_model(*v)) : v; };
                const auto a = on_scale(lsl), b = on_scale(usl);
                auto nominal = on_scale(target ? target : (lsl && usl ? std::optional<double>(0.5 * (*lsl + *usl)) : target));
                if (nominal && !std::isfinite(*nominal)) nominal.reset();
                if ((a && !std::isfinite(*a)) || (b && !std::isfinite(*b))) {
                    out.warnings.push_back("A specification limit lies outside the range of the distribution, so capability indices cannot be computed.");
                } else {
                    out.tables.push_back(capability_table(fit.mean, gamma * shock, long_term, a, b, nominal));
                    if (scale.active()) out.tables.back().footnotes.push_back("Calculated on the scale of the model.");
                }
            } else {
                out.warnings.push_back(grouped
                    ? "Capability indices are not computed for grouped data: the sigma of the model describes subgroup means, not individual values."
                    : "Capability indices need a process with a fixed mean, so they are not computed for a differenced series.");
            }
        }

        const size_t rows = grouped ? x.size() : data->source_rows;
        std::vector<double> save_resid(rows, kNaN), save_pred(rows, kNaN);
        for (size_t i = 0; i < n; ++i) {
            const size_t r = static_cast<size_t>(pts.row_number[i]) - 1;
            save_resid[r] = resid[i];
            save_pred[r] = scale.to_data(predicted[i]);
        }
        out.saveable_columns.push_back({"residuals", st::model::Column::make_numeric("ARIMA_RESID", std::move(save_resid))});
        out.saveable_columns.push_back({"predicted", st::model::Column::make_numeric("ARIMA_PRED", std::move(save_pred))});
        return out;
    }

private:
    static Result<ChartScale> make_scale(const ChartData& d, const std::string& transform, double power, double threshold, SpcDist dist,
                                         const std::vector<double>& params, const std::vector<std::optional<double>>& limits) {
        ChartScale s;
        if (transform == "None" && dist == SpcDist::Normal) return s;
        if (d.individuals.empty()) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Transformations and non-normal distributions need the original observations, not subgroup statistics.");
        }
        if (transform != "None") {
            auto t = make_transformation(d.individuals, transform, power, threshold, true, limits);
            if (!t) return t.error();
            s.transformation = *t;
            return s;
        }
        const double shift = spc_distribution_info(dist).positive ? threshold : 0.0;
        if (!params.empty()) {
            s.distribution = SpcDistribution{dist, params, shift, 0.0};
        } else {
            std::vector<double> u;
            for (double v : d.individuals) u.push_back(v - shift);
            auto fit = fit_spc_distribution(dist, u);
            if (!fit) return fit.error();
            fit->threshold = shift;
            s.distribution = *fit;
        }
        return s;
    }

    // Observations, subgroup means and ranges on the scale of the model.
    static Result<bool> rescale(ChartData& d, const ChartScale& scale) {
        const auto convert = [&](std::vector<double>& v) -> std::optional<st::core::Error> {
            for (double& a : v) {
                const double y = scale.to_model(a);
                if (!std::isfinite(y)) {
                    return st::core::make_error(ErrorCode::InvalidArgument, "The value " + fmt_num(a, 6) +
                        " cannot be converted: it lies at the end of the range that the distribution or transformation allows.");
                }
                a = y;
            }
            return std::nullopt;
        };
        if (auto e = convert(d.individuals)) return *e;
        if (d.groups.empty()) {
            d.series.values = d.individuals;
            return true;
        }
        for (size_t i = 0; i < d.groups.size(); ++i) {
            if (auto e = convert(d.groups[i])) return *e;
            const auto s = st::math::compute_summary_stats(d.groups[i]);
            d.series.values[i] = s.mean;
            d.range[i] = s.range;
        }
        return true;
    }

    static TableOutput coefficient_table(const ArimaOrder& o, const ArimaFit& fit, bool standard) {
        TableOutput t;
        t.key = "model";
        t.title = "ARIMA Model Summary";
        t.headers = {"Parameter", "Estimate", "Stnd. Error", "t", "P-value"};
        const auto add = [&](const std::string& name, double value, double se) {
            const auto cell = [](double v) { return std::isfinite(v) ? CellValue{v} : CellValue{std::monostate{}}; };
            const double ratio = value / se;
            t.rows.push_back({name, value, cell(se), cell(ratio),
                              cell(std::isfinite(ratio) ? st::math::t_two_sided_p(ratio, fit.df) : kNaN)});
        };
        const std::array<const char*, 4> names = {"AR", "SAR", "MA", "SMA"};
        size_t at = 0;
        std::array<double, 4> sums{};
        for (size_t b = 0; b < names.size(); ++b) {
            for (int i = 1; i <= o.blocks()[b]; ++i, ++at) {
                add(std::string(names[b]) + "(" + std::to_string(i) + ")", fit.coef[at], standard ? kNaN : fit.std_error[at]);
                sums[b] += fit.coef[at];
            }
        }
        if (o.constant) {
            add("Mean", fit.mean, fit.mean_se);
            add("Constant", fit.mean * (1.0 - sums[0]) * (1.0 - sums[1]), kNaN);
        }
        if (o.q + o.sq > 0) {
            t.footnotes.push_back("Moving average terms are subtracted (Box-Jenkins sign): a(t) - theta1 a(t-1) - ... "
                                  "Programs that add them show the opposite sign.");
        }
        if (o.n_lost() > 0 && o.constant) t.footnotes.push_back("The mean is that of the differenced series.");
        t.footnotes.push_back(standard ? "Coefficients entered as the established standard."
                                       : "Estimated by exact maximum likelihood. White noise variance = " + fmt_num(fit.sigma2, 6) +
                                             " with " + std::to_string(fit.df) + " degrees of freedom.");
        return t;
    }

    static TableOutput capability_table(double mean, double short_term, double long_term, std::optional<double> lsl,
                                        std::optional<double> usl, std::optional<double> target) {
        TableOutput t;
        t.key = "capability";
        t.title = "Capability Indices";
        t.headers = {"Index", "Short-Term Capability", "Long-Term Performance"};
        t.rows.push_back({std::string("Sigma"), short_term, long_term});
        if (lsl && usl) {
            t.rows.push_back({std::string("Cp/Pp"), (*usl - *lsl) / (6.0 * short_term), (*usl - *lsl) / (6.0 * long_term)});
            t.rows.push_back({std::string("CR/PR (%)"), 600.0 * short_term / (*usl - *lsl), 600.0 * long_term / (*usl - *lsl)});
        }
        const double room = std::min(usl ? *usl - mean : std::numeric_limits<double>::infinity(),
                                     lsl ? mean - *lsl : std::numeric_limits<double>::infinity());
        t.rows.push_back({std::string("Cpk/Ppk"), room / (3.0 * short_term), room / (3.0 * long_term)});
        if (lsl && usl) {
            const double nominal = target.value_or(0.5 * (*lsl + *usl));
            const double side = mean > nominal ? *usl - nominal : nominal - *lsl;
            t.rows.push_back({std::string("K"), std::monostate{}, side > 0.0 ? CellValue{(mean - nominal) / side} : CellValue{std::monostate{}}});
        }
        const auto dpm = [&](double s) {
            return 1e6 * ((usl ? st::math::normal_sf(*usl, mean, s) : 0.0) + (lsl ? st::math::normal_cdf(*lsl, mean, s) : 0.0));
        };
        t.rows.push_back({std::string("DPM"), dpm(short_term), dpm(long_term)});
        t.footnotes.push_back("Based on 6 sigma limits. Short-term sigma is the process sigma of the ARIMA model; "
                              "long-term sigma is the standard deviation of the data.");
        return t;
    }
};

}  // namespace

void register_arima_chart(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<ArimaChartProc>());
}

}  // namespace st::proc::spc
