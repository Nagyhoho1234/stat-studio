// =============================================================================
//  forecast_life_lifereg.cpp — LIFEREG, parametric life data regression
// =============================================================================

#include "forecast_life_common.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::fl_detail {
namespace {

using namespace st::engine;

// ---- Standardized distributions (documentation, equations 13-15) ----------------------------------

enum class Family { SmallestExtremeValue, Normal, Logistic };

struct LifeDistribution {
    std::string key;    // option value
    std::string label;
    Family family{Family::SmallestExtremeValue};
    bool log_time{false};
    bool fixed_scale{false};  // sigma = 1
};

const std::vector<LifeDistribution>& life_distributions() {
    static const std::vector<LifeDistribution> all = {
        {"Weibull", "Weibull", Family::SmallestExtremeValue, true, false},
        {"Lognormal", "Lognormal", Family::Normal, true, false},
        {"Normal", "Normal", Family::Normal, false, false},
        {"Exponential", "Exponential", Family::SmallestExtremeValue, true, true},
        {"ExtremeValue", "Smallest extreme value", Family::SmallestExtremeValue, false, false},
        {"Logistic", "Logistic", Family::Logistic, false, false},
        {"Loglogistic", "Loglogistic", Family::Logistic, true, false}};
    return all;
}

double std_cdf(Family f, double z) {
    switch (f) {
        case Family::SmallestExtremeValue: return -std::expm1(-std::exp(z));
        case Family::Normal: return st::math::normal_cdf(z);
        case Family::Logistic: return 1.0 / (1.0 + std::exp(-z));
    }
    return kNaN;
}

double std_quantile(Family f, double p) {
    switch (f) {
        case Family::SmallestExtremeValue: return std::log(-std::log1p(-p));
        case Family::Normal: return st::math::normal_quantile(p);
        case Family::Logistic: return std::log(p) - std::log1p(-p);
    }
    return kNaN;
}

// Mean failure time at location mu (documentation, table of mean failure times)
double mean_life(const LifeDistribution& d, double mu, double sigma) {
    switch (d.family) {
        case Family::SmallestExtremeValue:
            return d.log_time ? std::exp(mu + std::lgamma(1.0 + sigma)) : mu - std::numbers::egamma * sigma;
        case Family::Normal:
            return d.log_time ? std::exp(mu + 0.5 * sigma * sigma) : mu;
        case Family::Logistic:
            if (!d.log_time) return mu;
            // The integral diverges for sigma >= 1
            return sigma < 1.0 ? std::exp(mu + std::lgamma(1.0 + sigma) + std::lgamma(1.0 - sigma)) : kNaN;
    }
    return kNaN;
}

// Censoring state: 1 = failure, 0 = right-censored, -1 = left-censored
struct LogTerm {
    double value, d1, d2;
};

LogTerm normal_log_sf(double z) {
    const double sf = st::math::normal_sf(z);
    // Asymptotic tail beyond the range of the double format
    const double haz = sf > 0.0 ? st::math::normal_pdf(z) / sf : z + 1.0 / z;
    const double half_log_2pi = 0.5 * std::log(2.0 * std::numbers::pi);
    return {sf > 0.0 ? std::log(sf) : -0.5 * z * z - half_log_2pi - std::log(z), -haz, -haz * std::max(0.0, haz - z)};
}

// Contribution of one observation to the log-likelihood and its derivatives in z. Every term is
// concave in z for the three families.
LogTerm log_term(Family f, int state, double z) {
    switch (f) {
        case Family::SmallestExtremeValue: {
            const double ez = std::exp(z);
            if (state == 1) return {z - ez, 1.0 - ez, -ez};
            if (state == 0) return {-ez, -ez, -ez};
            const double g = ez < 1e-12 ? 1.0 : ez / std::expm1(ez);
            return {ez < 1e-12 ? z : std::log(-std::expm1(-ez)), std::isfinite(ez) ? g : 0.0,
                    std::isfinite(ez) ? std::min(0.0, g * (1.0 - ez - g)) : 0.0};
        }
        case Family::Normal: {
            if (state == 1) return {-0.5 * z * z - 0.5 * std::log(2.0 * std::numbers::pi), -z, -1.0};
            if (state == 0) return normal_log_sf(z);
            const LogTerm t = normal_log_sf(-z);
            return {t.value, -t.d1, t.d2};
        }
        case Family::Logistic: {
            const double cdf = 1.0 / (1.0 + std::exp(-z)), sf = 1.0 / (1.0 + std::exp(z));
            const double softplus = z > 0.0 ? z + std::log1p(std::exp(-z)) : std::log1p(std::exp(z));
            if (state == 1) return {z - 2.0 * softplus, sf - cdf, -2.0 * cdf * sf};
            if (state == 0) return {-softplus, -cdf, -cdf * sf};
            return {z - softplus, sf, -cdf * sf};
        }
    }
    return {kNaN, kNaN, kNaN};
}

// ---- Maximum likelihood ---------------------------------------------------------------------------

// Censored location-scale regression y = X beta + sigma e. In (delta, tau) = (beta / sigma, 1 / sigma)
// the log-likelihood is concave, so damped Newton steps reach the maximum whenever it exists.
struct LocationScaleFit {
    Eigen::VectorXd beta;
    double sigma{kNaN};
    double log_lik{kNaN};
    Eigen::MatrixXd cov;  // of (beta, sigma); the last row is zero when sigma is fixed
    bool converged{false};
};

LocationScaleFit fit_location_scale(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const std::vector<int>& state, Family family,
                                    std::optional<double> fixed_sigma, const st::core::JobContext& job) {
    const Eigen::Index n = X.rows(), k = X.cols();
    const Eigen::Index m = fixed_sigma ? k : k + 1;  // free parameters
    Eigen::MatrixXd W(n, k + 1);                     // z = W * (delta, tau)
    W.leftCols(k) = -X;
    W.col(k) = y;
    const double r_events = static_cast<double>(std::count(state.begin(), state.end(), 1));

    const auto eval = [&](const Eigen::VectorXd& th, Eigen::VectorXd* grad, Eigen::MatrixXd* info) {
        if (!(th(k) > 0.0)) return -std::numeric_limits<double>::infinity();
        const Eigen::VectorXd z = W * th;
        Eigen::VectorXd d1(n), d2(n);
        double ll = r_events * std::log(th(k));
        for (Eigen::Index i = 0; i < n; ++i) {
            const LogTerm t = log_term(family, state[static_cast<size_t>(i)], z(i));
            ll += t.value;
            d1(i) = t.d1;
            d2(i) = t.d2;
        }
        if (grad) {
            Eigen::VectorXd g = W.transpose() * d1;
            g(k) += r_events / th(k);
            *grad = g.head(m);
        }
        if (info) {
            Eigen::MatrixXd h = -(W.transpose() * d2.asDiagonal() * W);
            h(k, k) += r_events / (th(k) * th(k));
            *info = h.topLeftCorner(m, m);
        }
        return std::isfinite(ll) ? ll : -std::numeric_limits<double>::infinity();
    };

    LocationScaleFit out;
    Eigen::VectorXd th = Eigen::VectorXd::Zero(k + 1);
    th(k) = fixed_sigma ? 1.0 / *fixed_sigma : 1.0;
    Eigen::VectorXd grad;
    Eigen::MatrixXd info;
    double ll = eval(th, &grad, &info);
    if (!std::isfinite(ll)) return out;
    for (int iter = 0; iter < 200 && !out.converged; ++iter) {
        job.throw_if_cancelled();
        const Eigen::LDLT<Eigen::MatrixXd> ldlt(info);
        const Eigen::VectorXd step = ldlt.solve(grad);
        if (ldlt.info() != Eigen::Success || !step.allFinite()) return out;
        const auto moved = [&](double a) {
            Eigen::VectorXd t = th;
            t.head(m) += a * step;
            return t;
        };
        double a = 1.0;
        double cand = eval(moved(a), nullptr, nullptr);
        while (cand < ll && a > 1e-10) {
            a *= 0.5;
            cand = eval(moved(a), nullptr, nullptr);
        }
        out.converged = grad.dot(step) < 1e-16 * (1.0 + std::abs(ll)) || a <= 1e-10;
        if (cand >= ll) th = moved(a);
        ll = eval(th, &grad, &info);
        if (th.cwiseAbs().maxCoeff() > 1e7) return LocationScaleFit{};
    }
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(info);
    if (!out.converged || !ldlt.isPositive() || ldlt.vectorD().minCoeff() <= 1e-12 * ldlt.vectorD().maxCoeff()) {
        out.converged = false;
        return out;
    }
    out.sigma = 1.0 / th(k);
    out.beta = th.head(k) * out.sigma;
    out.log_lik = ll;
    // d(beta, sigma) / d(delta, tau)
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(k + 1, m);
    J.topLeftCorner(k, k).diagonal().setConstant(out.sigma);
    if (!fixed_sigma) {
        J.col(k).head(k) = -out.beta * out.sigma;
        J(k, k) = -out.sigma * out.sigma;
    }
    out.cov = J * ldlt.solve(Eigen::MatrixXd::Identity(m, m)) * J.transpose();
    return out;
}

// ---- Factors and terms ----------------------------------------------------------------------------

struct Factor {
    const st::model::Column* column{nullptr};
    std::string name;
    bool categorical{false};
    std::vector<std::string> levels;  // categorical; the first one is the reference

    [[nodiscard]] bool usable(size_t row) const {
        if (row >= column->size() || column->is_missing(row)) return false;
        if (column->type == st::model::ColumnType::Text) return !trim_copy(column->text[row]).empty();
        return st::core::is_finite_data(column->as_double(row));
    }
    [[nodiscard]] std::string level_text(size_t row) const {
        return column->type == st::model::ColumnType::Text ? trim_copy(column->text[row]) : fmt_num(column->as_double(row), 10);
    }
    [[nodiscard]] std::optional<double> level_index(const std::string& text) const {
        const auto it = std::find(levels.begin(), levels.end(), text);
        if (it == levels.end()) return std::nullopt;
        return static_cast<double>(it - levels.begin());
    }
    // Quantitative: the value. Categorical: index of the level, or none for an unknown level.
    [[nodiscard]] std::optional<double> value(size_t row) const {
        if (!usable(row)) return std::nullopt;
        return categorical ? level_index(level_text(row)) : std::optional<double>(column->as_double(row));
    }
    [[nodiscard]] std::string show(double v) const {
        return categorical ? levels[static_cast<size_t>(v)] : fmt_num(v, 6);
    }
};

struct Term {
    std::vector<size_t> factors;  // one factor, or two (equal ones: the square)
    std::string name;
};

struct DesignColumn {
    size_t term{0};
    std::vector<size_t> level;  // of each factor of the term; 0 for quantitative factors
    std::string name;
};

struct Design {
    std::vector<Factor> factors;
    std::vector<Term> terms;
    std::vector<DesignColumn> columns;  // after the constant

    [[nodiscard]] Eigen::VectorXd row(const std::vector<double>& at) const {
        Eigen::VectorXd x(static_cast<Eigen::Index>(columns.size()) + 1);
        x(0) = 1.0;
        for (size_t j = 0; j < columns.size(); ++j) {
            const Term& t = terms[columns[j].term];
            double v = 1.0;
            for (size_t i = 0; i < t.factors.size(); ++i) {
                const size_t f = t.factors[i];
                v *= factors[f].categorical ? (at[f] == static_cast<double>(columns[j].level[i]) ? 1.0 : 0.0) : at[f];
            }
            x(static_cast<Eigen::Index>(j) + 1) = v;
        }
        return x;
    }
};

std::vector<std::string> split_text(const std::string& raw, const char* separators) {
    std::vector<std::string> out;
    size_t from = 0;
    while (from <= raw.size()) {
        const size_t to = std::min(raw.find_first_of(separators, from), raw.size());
        if (std::string s = trim_copy(std::string_view(raw).substr(from, to - from)); !s.empty()) out.push_back(std::move(s));
        from = to + 1;
    }
    return out;
}

std::string normal_term_name(const std::string& s) {
    std::string out;
    for (char c : to_lower_copy(s)) {
        if (!std::isspace(static_cast<unsigned char>(c))) out += c;
    }
    return out;
}

const char* const kColors[] = {"#DC2626", "#2563EB", "#16A34A", "#D97706", "#7C3AED"};

// Percents printed in the table of percentiles of the documentation
std::vector<double> table_percents() {
    std::vector<double> p = {0.1, 0.5};
    for (int i = 1; i <= 10; ++i) p.push_back(i);
    for (int i = 15; i <= 90; i += 5) p.push_back(i);
    for (int i = 91; i <= 99; ++i) p.push_back(i);
    p.push_back(99.5);
    p.push_back(99.9);
    return p;
}

PlotSeries curve(std::string name, const char* color, std::string style = "solid") {
    PlotSeries s;
    s.name = std::move(name);
    s.kind = PlotKind::Line;
    s.show_line = true;
    s.show_markers = false;
    s.color = color;
    s.line_style = std::move(style);
    return s;
}

PlotSeries points(std::string name, const char* color = "#2563EB") {
    PlotSeries s;
    s.name = std::move(name);
    s.kind = PlotKind::Scatter;
    s.show_line = false;
    s.show_markers = true;
    s.color = color;
    return s;
}

// -----------------------------------------------------------------------------
// 7. LIFEREG — Life Data Regression
// -----------------------------------------------------------------------------
class LifeRegProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "LIFEREG",
            "Life Data Regression",
            "Describe/Reliability/Life Data Regression",
            "Describe",
            "Fits location-scale and log-location-scale regression models (Weibull, exponential, normal, lognormal, "
            "logistic, loglogistic, smallest extreme value) to censored failure times by maximum likelihood.",
            "Life Data Regression.md",
            {"aft", "lifereg", "survival-regression", "weibull", "lognormal", "loglogistic", "exponential", "censored"},
            {"AFT"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Failure / Censoring Time", InputKind::NumericColumn, true, "Response time column"},
            {"Censoring", "Censored", InputKind::AnyColumn, false,
             "0 = failure, 1 = right-censored, -1 = left-censored (see the Censoring codes option)"},
            {"Predictors", "Quantitative Factors", InputKind::AnyColumnList, false,
             "Numeric factors; text columns enter as categorical factors"},
            {"CategoricalFactors", "Categorical Factors", InputKind::AnyColumnList, false,
             "Numeric or text columns whose values are levels"}
        };
    }

    std::vector<OptionSpec> options() const override {
        std::vector<std::string> names;
        for (const auto& d : life_distributions()) names.push_back(d.key);
        return {
            {"Distribution", "Distribution", OptionKind::Enum, "Weibull", 0.0, 0.0, false, names,
             "Distribution of the failure times at fixed values of the factors"},
            {"ModelOrder", "Type of Model", OptionKind::Enum, "First", 0.0, 0.0, false, {"First", "Second"},
             "Second adds squares of quantitative factors and all two-factor interactions"},
            {"ExcludeTerms", "Exclude Terms", OptionKind::String, nullptr, 0.0, 0.0, false, {},
             "Terms left out of the model, e.g. voltage^2, voltage*temperature"},
            {"LevelOrder", "Order of Levels", OptionKind::String, nullptr, 0.0, 0.0, false, {},
             "Levels of categorical factors, reference level first, e.g. material: B, A, C; site: 2, 1"},
            censor_coding_option(),
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for all intervals"},
            {"FactorLevels", "Factor Values for Percentiles", OptionKind::String, nullptr, 0.0, 0.0, false, {},
             "Values at which percentiles are estimated and other factors are held, e.g. voltage=275, temperature=175. "
             "Unset: middle of the observed range, or the reference level"},
            {"Percentiles", "Plotted Percentiles (%)", OptionKind::String, "5, 50, 95", 0.0, 0.0, false, {},
             "Up to five percentages for the plot of the fitted model"},
            {"PlotFactor", "Plotted Factor", OptionKind::String, nullptr, 0.0, 0.0, false, {}, "Unset: the first factor"},
            {"PlotLow", "Plot From", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Unset: smallest observed value"},
            {"PlotHigh", "Plot To", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Unset: largest observed value"},
            {"PlotMean", "Plot Mean", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Adds the mean failure time"},
            {"PercentilePlotType", "Percentile Plot", OptionKind::Enum, "CumulativeDF", 0.0, 0.0, false,
             {"CumulativeDF", "SurvivorFunction"}, ""},
            {"PredictionRows", "Rows in Predictions", OptionKind::Enum, "ForecastsOnly", 0.0, 0.0, false,
             {"ForecastsOnly", "All"}, "ForecastsOnly: rows without a failure time"},
            {"ResidualKind", "Plotted Residuals", OptionKind::Enum, "Standardized", 0.0, 0.0, false,
             {"Residuals", "Standardized"}, ""},
            {"ResidualPlotType", "Residual Plot", OptionKind::Enum, "Scatterplot", 0.0, 0.0, false,
             {"Scatterplot", "NormalProbability", "Autocorrelation"}, ""},
            {"ResidualVersus", "Plot Residuals Versus", OptionKind::String, "Predicted", 0.0, 0.0, false, {},
             "Predicted, Row or the name of a quantitative factor"},
            {"NumberOfLags", "Number of Lags", OptionKind::Int, 10, 1.0, 200.0, true, {}, "For the autocorrelation function"},
            {"TrellisFactor", "Trellis Column Factor", OptionKind::String, nullptr, 0.0, 0.0, false, {},
             "Unset: the first factor that is not plotted"},
            {"TrellisFactor2", "Trellis Row Factor", OptionKind::String, nullptr, 0.0, 0.0, false, {}, "Optional second conditioning factor"},
            {"TrellisLevels", "Trellis Column Values", OptionKind::String, nullptr, 0.0, 0.0, false, {},
             "Unset: low, middle and high of a quantitative factor, every level of a categorical one"},
            {"TrellisLevels2", "Trellis Row Values", OptionKind::String, nullptr, 0.0, 0.0, false, {}, ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Estimated Regression Model", OutputKind::Table, true, {}},
            {"lr_tests", "Likelihood Ratio Tests", OutputKind::Table, true, {}},
            {"fit_summary", "Model Fit Statistics", OutputKind::Table, true, {}},
            {"percentiles", "Table of Percentiles", OutputKind::Table, true, {}},
            {"predictions", "Predictions", OutputKind::Table, true, {}},
            {"unusual_residuals", "Unusual Residuals", OutputKind::Table, true, {}},
            {"correlations", "Correlation Matrix", OutputKind::Table, true, {}},
            {"model_plot", "Plot of Fitted Model", OutputKind::Plot, true, {}},
            {"percentile_plot", "Percentile Plot", OutputKind::Plot, true, {}},
            {"percentile_prob_plot", "Percentile Probability Plot", OutputKind::Plot, true, {}},
            {"fitted_plot", "Observed versus Predicted", OutputKind::Plot, true, {}},
            {"residual_prob_plot", "Residual Probability Plot", OutputKind::Plot, true, {}},
            {"residual_plot", "Residual Plot", OutputKind::Plot, true, {}},
            {"trellis_plot", "Trellis Plot", OutputKind::Plot, false, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"predicted", "Predicted Values", "PREDICTED", "Fitted values"},
            {"se_mean", "Standard Errors of Means", "SEPREDICTED", "Standard errors of the location parameter"},
            {"lower_mean", "Lower Limits for Forecast Means", "LOWERMEAN", ""},
            {"upper_mean", "Upper Limits for Forecast Means", "UPPERMEAN", ""},
            {"residuals", "Residuals", "RESIDUALS", ""},
            {"std_residuals", "Standardized Residuals", "SRESIDUALS", ""},
            {"cox_snell", "Cox-Snell Residuals", "COXSNELL", "Estimated distribution function at the observed times"},
            {"coefficients", "Coefficients", "COEFFICIENTS", ""},
            {"percentages", "Percentages", "PERCENTAGES", ""},
            {"percentiles", "Percentiles", "PERCENTILES", ""},
            {"se_percentiles", "Stnd. Error of Percentiles", "SEPERCENTILES", ""},
            {"lower_percentiles", "Lower Percentile Conf. Limits", "LOWERPERCENTILES", ""},
            {"upper_percentiles", "Upper Percentile Conf. Limits", "UPPERPERCENTILES", ""}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        job.throw_if_cancelled();
        const std::string dist_key = to_lower_copy(req.option_str("Distribution", "Weibull"));
        const auto dist_it = std::find_if(life_distributions().begin(), life_distributions().end(),
                                          [&](const auto& d) { return to_lower_copy(d.key) == dist_key; });
        if (dist_it == life_distributions().end()) return invalid_arg("Unknown distribution: " + dist_key);
        const LifeDistribution& dist = *dist_it;

        const auto t_col = required_column(databook, req, "Time");
        if (!t_col) return t_col.error();
        const auto c_col = optional_column(databook, req, "Censoring");
        if (!c_col) return c_col.error();
        const std::string& time_name = (*t_col)->name;
        const bool one_is_event = event_is_one(req);

        Design design;
        for (const char* key : {"Predictors", "CategoricalFactors"}) {
            for (const auto& nm : req.input_list(key)) {
                const auto* c = databook.resolve_column(nm);
                if (!c) return invalid_arg("Predictor not found: " + nm);
                if (std::any_of(design.factors.begin(), design.factors.end(), [&](const Factor& f) { return f.column == c; })) {
                    return invalid_arg("Factor '" + c->name + "' was entered twice");
                }
                Factor f;
                f.column = c;
                f.name = c->name;
                f.categorical = std::string(key) == "CategoricalFactors" || c->type == st::model::ColumnType::Text;
                design.factors.push_back(std::move(f));
            }
        }
        if (design.factors.empty()) return invalid_arg("At least one predictor is required");

        // ---- Observations
        std::vector<std::string> warnings;
        std::vector<double> time;
        std::vector<int> state;
        std::vector<size_t> rows, forecast_rows;
        size_t n_bad_time = 0, n_no_code = 0, n_no_x = 0, n_sheet = (*t_col)->size(), n_time = 0;
        for (const auto& f : design.factors) n_sheet = std::max(n_sheet, f.column->size());
        for (size_t r = 0; r < n_sheet; ++r) {
            if (req.is_row_excluded(r)) continue;
            const bool complete = std::all_of(design.factors.begin(), design.factors.end(), [&](const Factor& f) { return f.usable(r); });
            const double t = (*t_col)->as_double(r);
            if (!st::core::is_finite_data(t)) {
                if (complete) forecast_rows.push_back(r);
                continue;
            }
            ++n_time;
            if (dist.log_time && t <= 0.0) {
                ++n_bad_time;
                continue;
            }
            int st = 1;
            if (*c_col) {
                const auto code = censor_state(**c_col, r, one_is_event);
                if (!code) return code.error();
                if (!code->has_value()) {
                    ++n_no_code;
                    continue;
                }
                st = **code;
            }
            if (!complete) {
                ++n_no_x;
                continue;
            }
            time.push_back(t);
            state.push_back(st);
            rows.push_back(r);
        }
        const auto left_out = [&](size_t count, const std::string& why) {
            if (count > 0) warnings.push_back(std::to_string(count) + " row(s) " + why + " were left out.");
        };
        left_out(n_bad_time, "with a zero or negative time");
        left_out(n_no_code, "without a censoring code");
        left_out(n_no_x, "with a missing predictor");
        const auto insufficient = [](std::string m) { return st::core::make_error(st::core::ErrorCode::InsufficientData, std::move(m)); };
        if (n_time == 0) return insufficient("No usable observations");
        for (const auto& f : design.factors) {
            bool any = false;
            for (size_t r = 0; r < n_sheet && !any; ++r) any = !req.is_row_excluded(r) && f.usable(r);
            if (!any) return insufficient("Predictor '" + f.name + "' has no usable values in the analysed rows");
        }
        const size_t n = time.size();
        if (n < 2) return insufficient("No complete observations");
        const auto n_events = static_cast<size_t>(std::count(state.begin(), state.end(), 1));
        const auto n_right = static_cast<size_t>(std::count(state.begin(), state.end(), 0));
        const size_t n_left = n - n_events - n_right;
        if (n_events == 0 && (n_right == 0 || n_left == 0)) {
            return insufficient("All observations are censored; at least one failure is required. " + censor_coding_note(req));
        }

        // ---- Levels and terms
        for (auto& f : design.factors) {
            if (!f.categorical) continue;
            for (size_t r : rows) {
                const std::string s = f.level_text(r);
                if (std::find(f.levels.begin(), f.levels.end(), s) == f.levels.end()) f.levels.push_back(s);
                if (f.levels.size() > 50) return invalid_arg("Categorical factor '" + f.name + "' has more than 50 levels");
            }
            const bool text = f.column->type == st::model::ColumnType::Text;
            std::sort(f.levels.begin(), f.levels.end(), [&](const std::string& a, const std::string& b) {
                return text ? a < b : std::stod(a) < std::stod(b);
            });
        }
        if (const auto err = reorder_levels(design, req.option_str("LevelOrder"))) return *err;
        for (size_t i = 0; i < design.factors.size(); ++i) design.terms.push_back({{i}, design.factors[i].name});
        if (to_lower_copy(req.option_str("ModelOrder", "First")) == "second") {
            for (size_t i = 0; i < design.factors.size(); ++i) {
                if (!design.factors[i].categorical) design.terms.push_back({{i, i}, design.factors[i].name + "^2"});
            }
            for (size_t i = 0; i < design.factors.size(); ++i) {
                for (size_t j = i + 1; j < design.factors.size(); ++j) {
                    design.terms.push_back({{i, j}, design.factors[i].name + "*" + design.factors[j].name});
                }
            }
        }
        for (const auto& raw : split_text(req.option_str("ExcludeTerms"), ",;")) {
            const std::string name = normal_term_name(raw);
            const auto it = std::find_if(design.terms.begin(), design.terms.end(), [&](const Term& t) {
                if (normal_term_name(t.name) == name) return true;
                return t.factors.size() == 2 && name == normal_term_name(design.factors[t.factors[1]].name + "*" + design.factors[t.factors[0]].name);
            });
            if (it == design.terms.end()) return invalid_arg("ExcludeTerms: '" + raw + "' is not a term of the model");
            design.terms.erase(it);
        }
        if (design.terms.empty()) return invalid_arg("Every term was excluded from the model");
        size_t n_columns = 0;
        for (size_t t = 0; t < design.terms.size(); ++t) {
            const auto& fs = design.terms[t].factors;
            const auto count = [&](size_t f) { return design.factors[f].categorical ? design.factors[f].levels.size() - 1 : size_t{1}; };
            for (size_t f : fs) {
                if (design.factors[f].categorical && design.factors[f].levels.size() < 2 && fs.size() == 1) {
                    warnings.push_back("Predictor '" + design.factors[f].name + "' was left out: it has only one level.");
                }
            }
            n_columns += count(fs[0]) * (fs.size() == 2 ? count(fs[1]) : 1);
            if (n_columns > 400) return invalid_arg("The model has more than 400 coefficients");
            for (size_t a = 1; a <= count(fs[0]); ++a) {
                for (size_t b = 1; b <= (fs.size() == 2 ? count(fs[1]) : 1); ++b) {
                    DesignColumn c;
                    c.term = t;
                    c.level = {a, b};
                    c.level.resize(fs.size());
                    if (fs.size() == 2 && fs[0] == fs[1]) {
                        c.name = design.terms[t].name;
                    } else {
                        for (size_t i = 0; i < fs.size(); ++i) {
                            const Factor& f = design.factors[fs[i]];
                            c.name += (i ? "*" : "") + f.name + (f.categorical ? "=" + f.levels[c.level[i]] : "");
                        }
                    }
                    design.columns.push_back(std::move(c));
                }
            }
        }

        // ---- Orthonormal basis X = Q R; dependent columns are dropped
        std::vector<std::vector<double>> settings(n);
        for (size_t i = 0; i < n; ++i) settings[i] = *factor_values(design, rows[i]);
        const auto n_i = static_cast<Eigen::Index>(n);
        {
            Eigen::MatrixXd full(n_i, static_cast<Eigen::Index>(design.columns.size()) + 1);
            for (Eigen::Index i = 0; i < n_i; ++i) full.row(i) = design.row(settings[static_cast<size_t>(i)]).transpose();
            std::vector<Eigen::VectorXd> basis;
            std::vector<DesignColumn> kept;
            for (size_t j = 0; j < design.columns.size(); ++j) {
                job.throw_if_cancelled();
                const Eigen::VectorXd raw = full.col(static_cast<Eigen::Index>(j) + 1);
                Eigen::VectorXd v = raw.array() - raw.mean();
                const double centred = v.norm();
                const bool constant = centred <= 1e-10 * raw.norm();
                for (int pass = 0; pass < 2 && !constant; ++pass) {
                    for (const auto& b : basis) v -= b.dot(v) * b;
                }
                if (constant || v.norm() <= 1e-8 * centred) {
                    warnings.push_back("Predictor '" + design.columns[j].name + "' was left out: it is " +
                                       (constant ? "constant." : "a linear combination of the other predictors."));
                    continue;
                }
                basis.push_back(v.normalized());
                kept.push_back(design.columns[j]);
            }
            design.columns = std::move(kept);
        }
        if (design.columns.empty()) return invalid_arg("No predictor varies in the analysed rows");
        const size_t k = design.columns.size() + 1;
        const auto k_i = static_cast<Eigen::Index>(k);
        const size_t n_par = k + (dist.fixed_scale ? 0 : 1);
        if (n < k + 2 || (n_events < 2 && !dist.fixed_scale && n_left + n_right < 2)) return insufficient("Insufficient observations/events for LIFEREG");

        Eigen::MatrixXd X(n_i, k_i);
        Eigen::VectorXd y(n_i);
        double log_jacobian = 0.0;  // sum of ln t over failures: density of t instead of ln t
        for (Eigen::Index i = 0; i < n_i; ++i) {
            const auto s = static_cast<size_t>(i);
            X.row(i) = design.row(settings[s]).transpose();
            y(i) = dist.log_time ? std::log(time[s]) : time[s];
            if (dist.log_time && state[s] == 1) log_jacobian += y(i);
        }
        const double y_mean = y.mean();
        const double y_sd = std::sqrt((y.array() - y_mean).square().sum() / static_cast<double>(n - 1));
        if (!(y_sd > 1e-12 * std::abs(y_mean)) || !(y_sd > 0.0)) return invalid_arg("All times are equal, so no regression can be fitted");
        const Eigen::VectorXd ys = (y.array() - y_mean) / y_sd;
        const double ll_shift = -static_cast<double>(n_events) * std::log(y_sd) - log_jacobian;

        struct ModelFit {
            bool ok{false};
            Eigen::VectorXd par;  // beta, sigma in the units of the data
            Eigen::MatrixXd cov;
            double log_lik{kNaN};
        };
        const auto fit_columns = [&](const std::vector<Eigen::Index>& use) {
            const auto m = static_cast<Eigen::Index>(use.size());
            Eigen::MatrixXd A(n_i, m);
            Eigen::VectorXd size(m);
            for (Eigen::Index j = 0; j < m; ++j) {
                A.col(j) = X.col(use[static_cast<size_t>(j)]);
                size(j) = A.col(j).norm() / std::sqrt(static_cast<double>(n));
                A.col(j) /= size(j);
            }
            const Eigen::HouseholderQR<Eigen::MatrixXd> qr(A);
            const Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(n_i, m) * std::sqrt(static_cast<double>(n));
            const Eigen::MatrixXd R = qr.matrixQR().topRows(m).triangularView<Eigen::Upper>();
            const auto f = fit_location_scale(Q, ys, state, dist.family,
                                              dist.fixed_scale ? std::optional<double>(1.0 / y_sd) : std::nullopt, job);
            ModelFit out;
            if (!f.converged) return out;
            Eigen::MatrixXd J = Eigen::MatrixXd::Zero(m + 1, m + 1);
            const Eigen::MatrixXd R_inv = R.triangularView<Eigen::Upper>().solve(Eigen::MatrixXd::Identity(m, m));
            J.topLeftCorner(m, m) = y_sd * std::sqrt(static_cast<double>(n)) * size.cwiseInverse().asDiagonal() * R_inv;
            J(m, m) = y_sd;
            Eigen::VectorXd par(m + 1);
            par << f.beta, f.sigma;
            out.par = J * par;
            out.par(0) += y_mean;  // the first column is the constant
            out.cov = J * f.cov * J.transpose();
            out.log_lik = f.log_lik + ll_shift;
            out.ok = out.par.allFinite() && out.cov.allFinite();
            return out;
        };
        std::vector<Eigen::Index> all(k);
        std::iota(all.begin(), all.end(), Eigen::Index{0});
        const ModelFit fit = fit_columns(all);
        const ModelFit null_fit = fit_columns({0});
        if (!fit.ok || !null_fit.ok) {
            return insufficient("The maximum likelihood estimates do not exist or are not finite: the predictors fit "
                                "the failure times exactly or separate failures from censored times. Use fewer predictors.");
        }

        const double sigma = fit.par(k_i);
        const double conf_pct = get_confidence_pct(req);
        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * conf_pct / 100.0);
        const double lr_chi2 = std::max(0.0, 2.0 * (fit.log_lik - null_fit.log_lik));
        const double lr_p = st::math::chi2_sf(lr_chi2, static_cast<double>(k - 1));
        const double aic = -2.0 * fit.log_lik + 2.0 * static_cast<double>(n_par);
        const double bic = -2.0 * fit.log_lik + static_cast<double>(n_par) * std::log(static_cast<double>(n));
        const auto to_time = [&](double v) { return dist.log_time ? std::exp(v) : v; };

        // Estimate, standard error and limits of x'beta + w sigma, on the scale of the times
        struct Estimate {
            double location, location_se, value, se, lower, upper;
        };
        const auto estimate = [&](const Eigen::VectorXd& x, double w) {
            Eigen::VectorXd g(k_i + 1);
            g << x, w;
            Estimate e{};
            e.location = g.dot(fit.par);
            e.location_se = std::sqrt(std::max(0.0, g.dot(fit.cov * g)));
            e.value = to_time(e.location);
            e.se = dist.log_time ? e.value * e.location_se : e.location_se;
            e.lower = to_time(e.location - z_crit * e.location_se);
            e.upper = to_time(e.location + z_crit * e.location_se);
            return e;
        };

        // ---- Residuals (equations 8-12)
        std::vector<Estimate> fitted(n);
        std::vector<double> predicted(n), residual(n), z(n), std_residual(n), cox_snell(n);
        for (size_t i = 0; i < n; ++i) {
            fitted[i] = estimate(X.row(static_cast<Eigen::Index>(i)).transpose(), 0.0);
            predicted[i] = fitted[i].value;
            residual[i] = time[i] - predicted[i];
            z[i] = (y(static_cast<Eigen::Index>(i)) - fitted[i].location) / sigma;
            std_residual[i] = dist.log_time ? std::exp(z[i]) : z[i];
            cox_snell[i] = std_cdf(dist.family, z[i]);
        }

        // ---- Factor settings for percentiles
        std::vector<double> lo(design.factors.size(), 0.0), hi(design.factors.size(), 0.0), hold(design.factors.size(), 0.0);
        for (size_t f = 0; f < design.factors.size(); ++f) {
            if (design.factors[f].categorical) continue;
            lo[f] = hi[f] = settings[0][f];
            for (const auto& s : settings) {
                lo[f] = std::min(lo[f], s[f]);
                hi[f] = std::max(hi[f], s[f]);
            }
            hold[f] = 0.5 * lo[f] + 0.5 * hi[f];
        }
        const auto find_factor = [&](const std::string& name) -> std::optional<size_t> {
            for (size_t f = 0; f < design.factors.size(); ++f) {
                if (to_lower_copy(design.factors[f].name) == to_lower_copy(trim_copy(name))) return f;
            }
            return std::nullopt;
        };
        const auto parse_value = [&](size_t f, const std::string& text) -> st::core::Result<double> {
            if (design.factors[f].categorical) {
                if (const auto idx = design.factors[f].level_index(trim_copy(text))) return *idx;
                return invalid_arg("'" + text + "' is not a level of factor '" + design.factors[f].name + "'");
            }
            const auto v = parse_numbers(text, design.factors[f].name);
            if (!v) return v.error();
            if (v->size() != 1) return invalid_arg("One value is needed for factor '" + design.factors[f].name + "'");
            return v->front();
        };
        for (const auto& item : split_text(req.option_str("FactorLevels"), ",;")) {
            const size_t eq = item.find('=');
            const auto f = eq == std::string::npos ? std::nullopt : find_factor(item.substr(0, eq));
            if (!f) return invalid_arg("FactorLevels: '" + item + "' must have the form factor=value with a factor of the model");
            const auto v = parse_value(*f, item.substr(eq + 1));
            if (!v) return v.error();
            hold[*f] = *v;
        }
        const auto settings_text = [&](const std::vector<double>& at, const std::vector<size_t>& skip = {}) {
            std::string s;
            for (size_t f = 0; f < design.factors.size(); ++f) {
                if (std::find(skip.begin(), skip.end(), f) != skip.end()) continue;
                s += (s.empty() ? "" : ", ") + design.factors[f].name + "=" + design.factors[f].show(at[f]);
            }
            return s;
        };
        const auto plot_percents = parse_numbers(req.option_str("Percentiles", "5, 50, 95"), "Percentiles");
        if (!plot_percents) return plot_percents.error();
        if (plot_percents->empty() || plot_percents->size() > 5 ||
            std::any_of(plot_percents->begin(), plot_percents->end(), [](double p) { return !(p > 0.0 && p < 100.0); })) {
            return invalid_arg("Percentiles: enter one to five percentages between 0 and 100");
        }
        const auto factor_option = [&](const char* key) -> st::core::Result<std::optional<size_t>> {
            const std::string name = req.option_str(key);
            if (name.empty()) return std::optional<size_t>{};
            const auto f = find_factor(name);
            if (!f) return invalid_arg(std::string(key) + ": '" + name + "' is not a factor of the model");
            return f;
        };
        const auto plot_factor_res = factor_option("PlotFactor");
        if (!plot_factor_res) return plot_factor_res.error();
        // A constant factor was left out of the model, so it is no choice for a plot
        const auto usable_factor = [&](std::optional<size_t> other) -> std::optional<size_t> {
            for (size_t f = 0; f < design.factors.size(); ++f) {
                if (f != other && (design.factors[f].categorical || hi[f] > lo[f])) return f;
            }
            return std::nullopt;
        };
        const size_t plot_factor = plot_factor_res->value_or(usable_factor(std::nullopt).value_or(0));

        // ---- Output
        ProcedureOutput out;
        out.warnings = warnings;
        out.procedure_id = "LIFEREG";
        out.title = "Life Data Regression (" + dist.label + "): " + time_name;
        out.scalars["log_likelihood"] = fit.log_lik;
        out.scalars["lr_chi2"] = lr_chi2;
        out.scalars["lr_pvalue"] = lr_p;
        out.scalars["scale"] = sigma;
        out.scalars["intercept"] = fit.par(0);
        out.scalars["slope_1"] = fit.par(1);
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        out.analysis_summary = dist.label + " regression of " + time_name + " (n=" + std::to_string(n) +
            ", events=" + std::to_string(n_events) + "): scale = " + fmt_num(sigma) + (dist.fixed_scale ? " (fixed)" : "") +
            ", LR chi2(" + std::to_string(k - 1) + ") = " + fmt_num(lr_chi2) +
            " (p = " + fmt_num(lr_p) + "), AIC = " + fmt_num(aic) + "." + (*c_col ? " " + censor_coding_note(req) : "");

        if (req.output_enabled("coefficients")) {
            TableOutput t;
            t.key = "coefficients";
            t.title = "Estimated Regression Model - " + dist.label;
            t.headers = {"Parameter", "Estimate", "Std. Error", "z-Statistic", "p-value", "Lower CI", "Upper CI"};
            for (Eigen::Index j = 0; j < k_i; ++j) {
                const double est = fit.par(j), se = std::sqrt(std::max(0.0, fit.cov(j, j)));
                const double zv = se > 0.0 ? est / se : kNaN;
                t.rows.push_back({cell_str(j == 0 ? "Intercept" : design.columns[static_cast<size_t>(j) - 1].name), cell_num(est), cell_num(se),
                                  cell_num(zv), cell_num(std::isnan(zv) ? kNaN : 2.0 * st::math::normal_sf(std::abs(zv))),
                                  cell_num(est - z_crit * se), cell_num(est + z_crit * se)});
            }
            // sigma = 0 is not a hypothesis. Its limits come from the normal approximation of ln sigma.
            const double se = std::sqrt(std::max(0.0, fit.cov(k_i, k_i)));
            if (dist.fixed_scale) {
                t.rows.push_back({cell_str("Scale (sigma)"), cell_num(1.0), cell_num(kNaN), cell_num(kNaN), cell_num(kNaN), cell_num(kNaN), cell_num(kNaN)});
                t.footnotes.push_back("The exponential distribution has a fixed scale of 1.");
            } else {
                const double factor = std::exp(z_crit * se / sigma);
                t.rows.push_back({cell_str("Scale (sigma)"), cell_num(sigma), cell_num(se), cell_num(kNaN), cell_num(kNaN), cell_num(sigma / factor),
                                  cell_num(sigma * factor)});
            }
            t.footnotes.push_back(fmt_num(conf_pct, 6) + "% limits from the large-sample normal approximation (of ln sigma for the scale).");
            t.footnotes.push_back((dist.log_time ? "Percentile: ln(time) = " : "Percentile: time = ") + std::string("linear predictor + sigma * ") +
                                  (dist.family == Family::Normal ? "standard normal quantile."
                                   : dist.family == Family::Logistic ? "ln(p / (1 - p))." : "ln(-ln(1 - p))."));
            for (const auto& f : design.factors) {
                if (f.categorical && !f.levels.empty()) {
                    t.footnotes.push_back("Factor " + f.name + ": coefficients are differences from level '" + f.levels[0] + "'.");
                }
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("lr_tests")) {
            TableOutput t;
            t.key = "lr_tests";
            t.title = "Likelihood Ratio Tests";
            t.headers = {"Factor", "Chi-Squared", "Df", "P-Value"};
            for (size_t term = 0; term < design.terms.size(); ++term) {
                std::vector<Eigen::Index> use = {0};
                for (size_t j = 0; j + 1 < k; ++j) {
                    if (design.columns[j].term != term) use.push_back(static_cast<Eigen::Index>(j) + 1);
                }
                const size_t df = k - use.size();
                if (df == 0) continue;
                const ModelFit reduced = fit_columns(use);
                const double chi2 = reduced.ok ? std::max(0.0, 2.0 * (fit.log_lik - reduced.log_lik)) : kNaN;
                t.rows.push_back({cell_str(design.terms[term].name), cell_num(chi2), cell_int(static_cast<int64_t>(df)),
                                  cell_num(st::math::chi2_sf(chi2, static_cast<double>(df)))});
            }
            t.footnotes.push_back("Each term is tested by leaving it out of the full model.");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("fit_summary")) {
            TableOutput t;
            t.key = "fit_summary";
            t.title = "Model Fit Summary";
            t.headers = {"Statistic", "Value"};
            t.rows = {
                {cell_str("Distribution"), cell_str(dist.label)},
                {cell_str("Observations"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Events"), cell_int(static_cast<int64_t>(n_events))},
                {cell_str("Right-Censored"), cell_int(static_cast<int64_t>(n_right))},
                {cell_str("Left-Censored"), cell_int(static_cast<int64_t>(n_left))},
                {cell_str("Log-Likelihood"), cell_num(fit.log_lik)},
                {cell_str("Null Log-Likelihood"), cell_num(null_fit.log_lik)},
                {cell_str("LR Chi-Square"), cell_num(lr_chi2)},
                {cell_str("LR p-value"), cell_num(lr_p)},
                {cell_str("AIC"), cell_num(aic)},
                {cell_str("BIC"), cell_num(bic)}
            };
            out.tables.push_back(std::move(t));
        }

        const std::vector<double> percents = table_percents();
        const Eigen::VectorXd x_hold = design.row(hold);
        std::vector<Estimate> pct;
        for (double p : percents) pct.push_back(estimate(x_hold, std_quantile(dist.family, p / 100.0)));
        const std::string at_text = settings_text(hold);
        const std::string pct_label = " " + fmt_num(conf_pct, 6) + "% limit";
        if (req.output_enabled("percentiles")) {
            TableOutput t;
            t.key = "percentiles";
            t.title = "Table of Percentiles for " + time_name + " at " + at_text;
            t.headers = {"Percent", "Percentile", "Std. Error", "Lower CI", "Upper CI"};
            for (size_t i = 0; i < pct.size(); ++i) {
                t.rows.push_back({cell_num(percents[i]), cell_num(pct[i].value), cell_num(pct[i].se), cell_num(pct[i].lower), cell_num(pct[i].upper)});
            }
            const double mean = mean_life(dist, x_hold.dot(fit.par.head(k_i)), sigma);
            t.footnotes.push_back(std::isfinite(mean) ? "Estimated mean failure time: " + fmt_num(mean, 6) + "."
                                                      : "The mean failure time is not finite for this scale parameter.");
            out.scalars["mean_life"] = mean;
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("predictions")) {
            const bool show_all = to_lower_copy(req.option_str("PredictionRows", "ForecastsOnly")) == "all";
            TableOutput t;
            t.key = "predictions";
            t.title = "Predictions for " + time_name;
            t.headers = {"Row", "Observed Value", "Fitted Value", "Std. Error", "Lower CL for Mean", "Upper CL for Mean"};
            std::map<size_t, std::vector<CellValue>> lines;
            const auto line = [&](size_t row, double observed, const Estimate& e) {
                lines[row] = {cell_int(static_cast<int64_t>(row + 1)), cell_num(observed), cell_num(e.value), cell_num(e.location_se), cell_num(e.lower), cell_num(e.upper)};
            };
            size_t unknown = 0;
            for (size_t r : forecast_rows) {
                const auto at = factor_values(design, r);
                if (at) line(r, kNaN, estimate(design.row(*at), 0.0));
                else ++unknown;
            }
            if (show_all) {
                for (size_t i = 0; i < n; ++i) line(rows[i], time[i], fitted[i]);
            }
            for (auto& [row, cells] : lines) t.rows.push_back(std::move(cells));
            if (unknown > 0) t.footnotes.push_back(std::to_string(unknown) + " row(s) have a factor level that does not occur in the data.");
            t.footnotes.push_back(std::string("Fitted value: ") + (dist.log_time ? "exp(linear predictor)" : "linear predictor") +
                                  "; standard errors are those of the linear predictor.");
            if (t.rows.empty()) t.footnotes.push_back("No row has factor values without a failure time.");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("unusual_residuals")) {
            TableOutput t;
            t.key = "unusual_residuals";
            t.title = "Unusual Residuals for " + time_name;
            t.headers = {"Row", "Y", "Predicted Y", "Residual", "Standardized Residual", "Cox-Snell Residual"};
            for (size_t i = 0; i < n; ++i) {
                if (cox_snell[i] >= 0.025 && cox_snell[i] <= 0.975) continue;
                t.rows.push_back({cell_int(static_cast<int64_t>(rows[i] + 1)), cell_num(time[i]), cell_num(predicted[i]), cell_num(residual[i]),
                                  cell_num(std_residual[i]), cell_num(cox_snell[i])});
            }
            t.footnotes.push_back("Rows with a Cox-Snell residual below 0.025 or above 0.975. Values outside 0.00135 to 0.99865 deserve particular attention.");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("correlations")) {
            TableOutput t;
            t.key = "correlations";
            t.title = "Correlation Matrix for Coefficient Estimates";
            t.headers = {""};
            for (Eigen::Index j = 0; j < k_i; ++j) t.headers.push_back(j == 0 ? "Intercept" : design.columns[static_cast<size_t>(j) - 1].name);
            for (Eigen::Index i = 0; i < k_i; ++i) {
                std::vector<CellValue> cells = {cell_str(t.headers[static_cast<size_t>(i) + 1])};
                for (Eigen::Index j = 0; j < k_i; ++j) cells.push_back(cell_num(i == j ? 1.0 : fit.cov(i, j) / std::sqrt(fit.cov(i, i) * fit.cov(j, j))));
                t.rows.push_back(std::move(cells));
            }
            out.tables.push_back(std::move(t));
        }

        // Percentile curves against one factor
        const bool plot_mean = req.option_bool("PlotMean", false);
        const auto model_plot = [&](std::vector<double> at, std::vector<size_t> fixed) -> st::core::Result<PlotSpec> {
            const Factor& pf = design.factors[plot_factor];
            std::vector<double> xs;
            if (pf.categorical) {
                xs = index_seq(pf.levels.size(), 0.0);
            } else {
                const double a = req.option_double("PlotLow", lo[plot_factor]), b = req.option_double("PlotHigh", hi[plot_factor]);
                if (!(b > a)) return invalid_arg("PlotHigh must be larger than PlotLow");
                xs = index_seq(61, a, (b - a) / 60.0);
            }
            PlotSpec p;
            p.kind = pf.categorical ? PlotKind::Scatter : PlotKind::Line;
            p.x_label = pf.name;
            p.y_label = time_name;
            if (pf.categorical) {
                p.x_label += " (";
                for (size_t i = 0; i < pf.levels.size(); ++i) p.x_label += (i ? ", " : "") + std::to_string(i + 1) + " = " + pf.levels[i];
                p.x_label += ")";
            }
            fixed.push_back(plot_factor);
            p.subtitle = settings_text(at, fixed);
            for (size_t c = 0; c <= plot_percents->size(); ++c) {
                const bool mean_curve = c == plot_percents->size();
                if (mean_curve && !plot_mean) break;
                PlotSeries s = curve(mean_curve ? "Mean" : fmt_num((*plot_percents)[c], 6) + "%", mean_curve ? "#111827" : kColors[c],
                                     mean_curve ? "dash" : "solid");
                s.show_markers = pf.categorical;
                for (double v : xs) {
                    at[plot_factor] = v;
                    const Eigen::VectorXd x = design.row(at);
                    s.x.push_back(pf.categorical ? v + 1.0 : v);
                    s.y.push_back(mean_curve ? mean_life(dist, x.dot(fit.par.head(k_i)), sigma)
                                             : estimate(x, std_quantile(dist.family, (*plot_percents)[c] / 100.0)).value);
                }
                p.series.push_back(std::move(s));
            }
            return p;
        };
        if (req.output_enabled("model_plot")) {
            auto p = model_plot(hold, {});
            if (!p) return p.error();
            p->key = "model_plot";
            p->title = "Plot of Fitted Model - " + dist.label + " percentiles";
            out.plots.push_back(std::move(*p));
        }

        const bool survivor = to_lower_copy(req.option_str("PercentilePlotType", "CumulativeDF")) == "survivorfunction";
        const std::string z_label = dist.family == Family::Normal ? "Normal quantile" : dist.family == Family::Logistic ? "ln(p / (1 - p))" : "ln(-ln(1 - p))";
        for (const bool probability : {false, true}) {
            const char* key = probability ? "percentile_prob_plot" : "percentile_plot";
            if (!req.output_enabled(key)) continue;
            PlotSpec p;
            p.key = key;
            p.title = probability ? "Percentile Probability Plot (" + dist.label + ")" : "Percentile Plot";
            p.subtitle = at_text;
            p.kind = PlotKind::Line;
            p.x_label = probability && dist.log_time ? "ln(" + time_name + ")" : time_name;
            p.y_label = probability ? z_label : survivor ? "Survival probability" : "Failure probability";
            PlotSeries mid = curve("Percentile", "#2563EB"), low = curve("Lower" + pct_label, "#DC2626", "dash"), up = curve("Upper" + pct_label, "#DC2626", "dash");
            for (size_t i = 0; i < pct.size(); ++i) {
                const double q = percents[i] / 100.0;
                const double v = probability ? std_quantile(dist.family, q) : survivor ? 1.0 - q : q;
                const auto x_of = [&](double t) { return probability && dist.log_time ? std::log(t) : t; };
                mid.x.push_back(x_of(pct[i].value));
                low.x.push_back(x_of(pct[i].lower));
                up.x.push_back(x_of(pct[i].upper));
                for (auto* s : {&mid, &low, &up}) s->y.push_back(v);
            }
            p.series = {std::move(mid), std::move(low), std::move(up)};
            out.plots.push_back(std::move(p));
        }

        // Points by censoring state
        const auto by_state = [&](PlotSpec& p, const std::vector<double>& px, const std::vector<double>& py) {
            const std::pair<int, std::pair<const char*, const char*>> kinds[] = {
                {1, {"Failures", "#2563EB"}}, {0, {"Right-censored", "#D97706"}}, {-1, {"Left-censored", "#7C3AED"}}};
            for (const auto& [code, look] : kinds) {
                PlotSeries s = points(look.first, look.second);
                for (size_t i = 0; i < n; ++i) {
                    if (state[i] != code) continue;
                    s.x.push_back(px[i]);
                    s.y.push_back(py[i]);
                    s.row_indices.push_back(rows[i]);
                }
                if (!s.x.empty()) p.series.push_back(std::move(s));
            }
        };
        if (req.output_enabled("fitted_plot")) {
            PlotSpec p;
            p.key = "fitted_plot";
            p.title = "Observed versus Predicted " + time_name;
            p.kind = PlotKind::Scatter;
            p.x_label = std::string("Predicted ") + (dist.log_time ? "exp(linear predictor)" : "linear predictor");
            p.y_label = "Observed";
            by_state(p, predicted, time);
            PlotSeries d = curve("Observed = predicted", "#64748B", "dash");
            const auto [a, b] = std::minmax_element(predicted.begin(), predicted.end());
            d.x = d.y = {*a, *b};
            p.series.push_back(std::move(d));
            out.plots.push_back(std::move(p));
        }

        const std::string std_name = dist.log_time ? "ln(standardized residual)" : "Standardized residual";
        if (req.output_enabled("residual_prob_plot")) {
            PlotSpec p;
            p.key = "residual_prob_plot";
            p.title = dist.label + " Probability Plot of Standardized Residuals";
            p.kind = PlotKind::ProbabilityPlot;
            p.x_label = std_name;
            p.y_label = z_label;
            if (n_left > 0) {
                out.warnings.push_back("The residual probability plot is not available with left-censored data.");
            } else {
                // Median ranks, adjusted for right-censored residuals (Johnson)
                std::vector<size_t> order(n);
                std::iota(order.begin(), order.end(), size_t{0});
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return z[a] != z[b] ? z[a] < z[b] : state[a] > state[b]; });
                PlotSeries s = points("Residuals"), line = curve(dist.label, "#DC2626");
                double rank = 0.0;
                const double total = static_cast<double>(n);
                for (size_t i = 0; i < n; ++i) {
                    if (state[order[i]] != 1) continue;
                    rank += (total + 1.0 - rank) / (total + 1.0 - static_cast<double>(i));
                    s.x.push_back(z[order[i]]);
                    s.y.push_back(std_quantile(dist.family, (rank - 0.3) / (total + 0.4)));
                    s.row_indices.push_back(rows[order[i]]);
                }
                if (!s.x.empty()) {
                    line.x = line.y = {std::min(s.x.front(), s.y.front()), std::max(s.x.back(), s.y.back())};
                    p.series = {std::move(s), std::move(line)};
                    out.plots.push_back(std::move(p));
                }
            }
        }

        if (req.output_enabled("residual_plot")) {
            const bool standardized = to_lower_copy(req.option_str("ResidualKind", "Standardized")) == "standardized";
            const std::vector<double>& e = standardized ? z : residual;
            const std::string e_name = standardized ? std_name : "Residual";
            const std::string type = to_lower_copy(req.option_str("ResidualPlotType", "Scatterplot"));
            PlotSpec p;
            p.key = "residual_plot";
            p.kind = PlotKind::Scatter;
            if (type == "scatterplot") {
                const std::string versus = req.option_str("ResidualVersus", "Predicted");
                std::vector<double> xs = predicted;
                p.x_label = "Predicted " + time_name;
                if (to_lower_copy(versus) == "row") {
                    p.x_label = "Row";
                    for (size_t i = 0; i < n; ++i) xs[i] = static_cast<double>(rows[i] + 1);
                } else if (to_lower_copy(versus) != "predicted") {
                    const auto f = find_factor(versus);
                    if (!f) return invalid_arg("ResidualVersus: '" + versus + "' is neither Predicted, Row nor a factor of the model");
                    p.x_label = design.factors[*f].name + (design.factors[*f].categorical ? " (level number)" : "");
                    for (size_t i = 0; i < n; ++i) xs[i] = settings[i][*f] + (design.factors[*f].categorical ? 1.0 : 0.0);
                }
                p.title = "Residual Plot for " + time_name;
                p.y_label = e_name;
                by_state(p, xs, e);
                p.ref_lines.push_back({true, 0.0, "", "#64748B", "solid"});
            } else if (type == "normalprobability") {
                p.kind = PlotKind::ProbabilityPlot;
                p.title = "Normal Probability Plot for " + time_name;
                p.x_label = e_name;
                p.y_label = "Normal quantile";
                PlotSeries s = points("Residuals"), line = curve("Line through the quartiles", "#DC2626");
                s.x = e;
                std::sort(s.x.begin(), s.x.end());
                for (size_t i = 0; i < n; ++i) s.y.push_back(st::math::normal_quantile((static_cast<double>(i) + 0.625) / (static_cast<double>(n) + 0.25)));
                const double q1 = st::math::compute_summary_stats(e).q1, q3 = st::math::compute_summary_stats(e).q3;
                if (q3 > q1) {
                    const double slope = 2.0 * st::math::normal_quantile(0.75) / (q3 - q1);
                    line.x = {s.x.front(), s.x.back()};
                    for (double v : line.x) line.y.push_back(slope * (v - 0.5 * (q1 + q3)));
                    p.series.push_back(std::move(line));
                }
                p.series.insert(p.series.begin(), std::move(s));
            } else {
                p.kind = PlotKind::Bar;
                p.title = "Residual Autocorrelations for " + time_name;
                p.x_label = "Lag";
                p.y_label = "Autocorrelation";
                const size_t lags = std::min(static_cast<size_t>(std::max(1, req.option_int("NumberOfLags", 10))), n - 1);
                const double mean = std::accumulate(e.begin(), e.end(), 0.0) / static_cast<double>(n);
                double c0 = 0.0, sum_sq = 0.0;
                for (double v : e) c0 += (v - mean) * (v - mean);
                PlotSeries s, up = curve("Upper" + pct_label, "#DC2626", "dash"), low = curve("Lower" + pct_label, "#DC2626", "dash");
                s.name = "Autocorrelation";
                s.kind = PlotKind::Bar;
                s.color = "#2563EB";
                for (size_t lag = 1; lag <= lags && c0 > 0.0; ++lag) {
                    double c = 0.0;
                    for (size_t i = lag; i < n; ++i) c += (e[i] - mean) * (e[i - lag] - mean);
                    const double limit = z_crit * std::sqrt((1.0 + 2.0 * sum_sq) / static_cast<double>(n));
                    for (auto* q : {&s, &up, &low}) q->x.push_back(static_cast<double>(lag));
                    s.y.push_back(c / c0);
                    up.y.push_back(limit);
                    low.y.push_back(-limit);
                    sum_sq += (c / c0) * (c / c0);
                }
                p.series = {std::move(s), std::move(up), std::move(low)};
            }
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("trellis_plot", false)) {
            auto c1 = factor_option("TrellisFactor");
            if (!c1) return c1.error();
            const auto c2 = factor_option("TrellisFactor2");
            if (!c2) return c2.error();
            if (!c1->has_value()) *c1 = usable_factor(plot_factor);
            if (!c1->has_value()) {
                out.warnings.push_back("A trellis plot needs at least two factors.");
            } else {
                if (**c1 == plot_factor || (c2->has_value() && (**c2 == plot_factor || **c2 == **c1))) {
                    return invalid_arg("The plotted factor and the trellis factors must be different");
                }
                const auto levels_of = [&](size_t f, const char* key) -> st::core::Result<std::vector<double>> {
                    std::vector<double> v;
                    for (const auto& s : split_text(req.option_str(key), ",;")) {
                        const auto one = parse_value(f, s);
                        if (!one) return one.error();
                        v.push_back(*one);
                    }
                    if (v.empty()) v = design.factors[f].categorical ? index_seq(design.factors[f].levels.size(), 0.0)
                                                                    : std::vector<double>{lo[f], 0.5 * lo[f] + 0.5 * hi[f], hi[f]};
                    return v;
                };
                const auto cols = levels_of(**c1, "TrellisLevels");
                if (!cols) return cols.error();
                st::core::Result<std::vector<double>> row_values = std::vector<double>{0.0};
                if (c2->has_value()) row_values = levels_of(**c2, "TrellisLevels2");
                if (!row_values) return row_values.error();
                if (cols->size() * row_values->size() > 25) return invalid_arg("A trellis plot can have at most 25 panels");
                std::vector<PlotSpec> panels;
                double y_lo = std::numeric_limits<double>::infinity(), y_hi = -y_lo;
                for (double rv : *row_values) {
                    for (double cv : *cols) {
                        std::vector<double> at = hold;
                        std::vector<size_t> fixed = {**c1};
                        at[**c1] = cv;
                        std::string title = design.factors[**c1].name + " = " + design.factors[**c1].show(cv);
                        if (c2->has_value()) {
                            at[**c2] = rv;
                            fixed.push_back(**c2);
                            title += ", " + design.factors[**c2].name + " = " + design.factors[**c2].show(rv);
                        }
                        auto p = model_plot(at, fixed);
                        if (!p) return p.error();
                        p->key = "trellis_plot" + (panels.empty() ? std::string() : "_" + std::to_string(panels.size() + 1));
                        p->title = "Plot of Fitted Model: " + title;
                        for (const auto& s : p->series) {
                            for (double v : s.y) {
                                if (!std::isfinite(v)) continue;
                                y_lo = std::min(y_lo, v);
                                y_hi = std::max(y_hi, v);
                            }
                        }
                        panels.push_back(std::move(*p));
                    }
                }
                for (auto& p : panels) {
                    if (y_hi > y_lo) {  // the same scale in every panel
                        p.has_y_bounds = true;
                        p.y_min = dist.log_time ? 0.0 : y_lo - 0.05 * (y_hi - y_lo);
                        p.y_max = y_hi + 0.05 * (y_hi - y_lo);
                    }
                    out.plots.push_back(std::move(p));
                }
            }
        }

        // ---- Saved columns
        const auto by_row = [&](const char* key, const char* name, const std::function<double(size_t)>& f,
                                const std::function<double(const Estimate&)>& forecast = {}) {
            std::vector<double> v((*t_col)->size(), kNaN);
            for (size_t i = 0; i < n; ++i) v[rows[i]] = f(i);
            if (forecast) {
                v.resize(std::max(v.size(), n_sheet), kNaN);
                for (size_t r : forecast_rows) {
                    if (const auto at = factor_values(design, r)) v[r] = forecast(estimate(design.row(*at), 0.0));
                }
            }
            out.saveable_columns.push_back({key, st::model::Column::make_numeric(name, std::move(v))});
        };
        by_row("predicted", "PREDICTED", [&](size_t i) { return predicted[i]; }, [](const Estimate& e) { return e.value; });
        by_row("se_mean", "SEPREDICTED", [&](size_t i) { return fitted[i].location_se; }, [](const Estimate& e) { return e.location_se; });
        by_row("lower_mean", "LOWERMEAN", [&](size_t i) { return fitted[i].lower; }, [](const Estimate& e) { return e.lower; });
        by_row("upper_mean", "UPPERMEAN", [&](size_t i) { return fitted[i].upper; }, [](const Estimate& e) { return e.upper; });
        by_row("residuals", "RESIDUALS", [&](size_t i) { return residual[i]; });
        by_row("std_residuals", "SRESIDUALS", [&](size_t i) { return std_residual[i]; });
        by_row("cox_snell", "COXSNELL", [&](size_t i) { return cox_snell[i]; });
        const auto list = [&](const char* key, const char* name, std::vector<double> v) {
            out.saveable_columns.push_back({key, st::model::Column::make_numeric(name, std::move(v))});
        };
        list("coefficients", "COEFFICIENTS", std::vector<double>(fit.par.data(), fit.par.data() + fit.par.size()));
        std::vector<double> v, se, lower, upper;
        for (const auto& e : pct) {
            v.push_back(e.value);
            se.push_back(e.se);
            lower.push_back(e.lower);
            upper.push_back(e.upper);
        }
        list("percentages", "PERCENTAGES", percents);
        list("percentiles", "PERCENTILES", std::move(v));
        list("se_percentiles", "SEPERCENTILES", std::move(se));
        list("lower_percentiles", "LOWERPERCENTILES", std::move(lower));
        list("upper_percentiles", "UPPERPERCENTILES", std::move(upper));
        return out;
    }

private:
    // State of a row, or no value when the code is missing. -1 = left-censored is accepted in
    // addition to the codes of parse_event_flag.
    static st::core::Result<std::optional<int>> censor_state(const st::model::Column& col, size_t row, bool one_is_event) {
        if (row < col.size() && !col.is_missing(row)) {
            if (col.type == st::model::ColumnType::Text) {
                const std::string s = to_lower_copy(trim_copy(col.text[row]));
                if (s == "-1" || s == "l" || s == "left" || s == "left-censored") return std::optional<int>(-1);
            } else if (col.as_double(row) == -1.0) {
                return std::optional<int>(-1);
            }
        }
        const auto flag = parse_event_flag(col, row, one_is_event);
        if (!flag) return invalid_arg("Censoring column '" + col.name + "', row " + std::to_string(row + 1) +
                                      ": invalid code. Use 0 and 1, and -1 for left-censored values.");
        if (*flag < 0) return std::optional<int>{};
        return std::optional<int>(*flag);
    }

    static std::optional<std::vector<double>> factor_values(const Design& d, size_t row) {
        std::vector<double> v;
        for (const auto& f : d.factors) {
            const auto one = f.value(row);
            if (!one) return std::nullopt;
            v.push_back(*one);
        }
        return v;
    }

    // "factor: level, level; factor: level" moves the listed levels to the front
    static std::optional<st::core::Error> reorder_levels(Design& d, const std::string& text) {
        for (const auto& item : split_text(text, ";")) {
            const size_t colon = item.find(':');
            const std::string name = colon == std::string::npos ? item : trim_copy(item.substr(0, colon));
            const auto f = std::find_if(d.factors.begin(), d.factors.end(), [&](const Factor& x) {
                return x.categorical && to_lower_copy(x.name) == to_lower_copy(name);
            });
            if (colon == std::string::npos || f == d.factors.end()) {
                return invalid_arg("LevelOrder: '" + item + "' must have the form factor: level, level with a categorical factor");
            }
            std::vector<std::string> order;
            for (const auto& level : split_text(item.substr(colon + 1), ",")) {
                if (!f->level_index(level) || std::find(order.begin(), order.end(), level) != order.end()) {
                    return invalid_arg("LevelOrder: '" + level + "' is not a level of factor '" + f->name + "' or is listed twice");
                }
                order.push_back(level);
            }
            for (const auto& level : f->levels) {
                if (std::find(order.begin(), order.end(), level) == order.end()) order.push_back(level);
            }
            f->levels = std::move(order);
        }
        return std::nullopt;
    }
};

}  // namespace

void register_forecast_life_lifereg(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<LifeRegProcedure>());
}

}  // namespace st::proc::fl_detail
