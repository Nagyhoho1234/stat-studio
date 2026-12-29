#include "describe_tolerance.hpp"

#include "describe_charts.hpp"
#include "describe_gofpane.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/optimize.hpp"

#include <boost/math/distributions/beta.hpp>
#include <boost/math/distributions/non_central_t.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace st::proc::detail {

namespace {

using st::core::ErrorCode;
using st::core::make_error;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double noncentral_t_quantile(double p, double df, double noncentrality) {
    return boost::math::quantile(boost::math::non_central_t_distribution<double>(df, noncentrality), p);
}

// One-sided limits of the specification for tail alpha = 1 - confidence and proportion p. Two-sided limits use
// alpha / 2 and (1 + p) / 2.
struct Bounds {
    double lower, upper;
};

Bounds exponential_bounds(double mean, double n, double p, double alpha) {
    // The specification prints ln(1 - P) in the lower and ln(P) in the upper limit; as the density falls from 0, at least a
    // proportion P lies above the lower limit only when they are exchanged.
    return {-2.0 * n * mean * std::log(p) / st::math::chi2_quantile(1.0 - alpha, 2.0 * n),
            -2.0 * n * mean * std::log1p(-p) / st::math::chi2_quantile(alpha, 2.0 * n)};
}

Bounds exponential2_bounds(double threshold, double mean, double n, double p, double alpha) {
    const double k1 = 1.0 - std::exp((n * std::log(p) - std::log(alpha)) / (n - 1.0));
    const double g = 1.71 + 1.57 * std::log(std::log(1.0 / alpha));
    const double k2 = n * st::math::chi2_quantile(p, 2.0) / st::math::chi2_quantile(alpha, 2.0 * n - 2.0) -
                      (g > 0.0 ? n * std::pow(g / n, 1.63 + 0.39 * g) : 0.0);
    return {threshold + k1 * mean, threshold + k2 * mean};
}

Bounds cauchy_bounds(double mode, double scale, double n, double p, double alpha) {
    const double q = std::tan(kPi * (0.5 - p));
    const double k = st::math::normal_quantile(1.0 - alpha) / std::sqrt(n) * std::sqrt(2.0 + 2.0 * q * q) - q;
    return {mode - k * scale, mode + k * scale};
}

Bounds laplace_bounds(double mean, double scale, double n, double p, double alpha) {
    // k solves sqrt(n) (k + b) = z sqrt(1 + k^2), b = ln(2 (1 - P)): location and scale estimates are asymptotically
    // independent with variance scale^2 / n. The specification prints 2 b instead of b^2 under the root, which makes the root
    // of a negative number for the usual proportions.
    const double b = std::log(2.0 * (1.0 - p)), z = st::math::normal_quantile(1.0 - alpha);
    if (!(n > z * z)) return {kNaN, kNaN};
    const double k = (-n * b + z * std::sqrt(n * (1.0 + b * b) - z * z)) / (n - z * z);
    return {mean - k * scale, mean + k * scale};
}

Bounds largest_extreme_bounds(double mode, double scale, double n, double p, double alpha) {
    const double root = std::sqrt(n);
    const auto t = [&](double tail, double q) {
        return mode + scale * noncentral_t_quantile(tail, n - 1.0, -root * std::log(-std::log(q))) / std::sqrt(n - 1.0);
    };
    return {t(alpha, 1.0 - p), t(1.0 - alpha, p)};
}

// Likelihood ratio confidence limits for the percentile of a Weibull distribution with cumulative probability q
// ("Weibull Analysis" specification). logs: logarithms of the data, which follow a smallest extreme value distribution.
double weibull_percentile_limit(const std::vector<double>& logs, double mode, double scale, double max_ll, double q, double confidence, bool lower) {
    const double n = static_cast<double>(logs.size()), w = std::log(-std::log1p(-q));
    const double crit = 0.5 * st::math::chi2_quantile(confidence, 1.0);
    double mean = 0.0;
    for (double v : logs) mean += v / n;
    const auto ll = [&](double mu, double s) {
        double e = 0.0;
        for (double v : logs) e += std::exp((v - mu) / s);
        return n * (mean - mu) / s - e - n * std::log(s);
    };
    const auto drop = [&](double x) {  // of the log-likelihood when the percentile is x
        const auto opt = st::math::minimize_1d([&](double u) {
            const double s = scale * std::exp(u), v = ll(x - w * s, s);
            return std::isfinite(v) ? -v : 1e300;
        }, -3.0, 3.0, 1e-10, 200);
        return max_ll + opt.fval;
    };
    const double at = mode + w * scale, sign = lower ? -1.0 : 1.0;
    double inner = 0.0, outer = scale / std::sqrt(n);
    for (int i = 0; i < 60 && drop(at + sign * outer) < crit; ++i) {
        inner = outer;
        outer *= 2.0;
    }
    for (int i = 0; i < 60; ++i) {
        const double mid = 0.5 * (inner + outer);
        (drop(at + sign * mid) < crit ? inner : outer) = mid;
    }
    return std::exp(at + sign * 0.5 * (inner + outer));
}

DistributionFit normal_fit(const std::vector<double>& x, double mean, double sd, const std::string& label) {
    DistributionFit f;
    f.info = &dist_info(st::math::DistKind::Normal);
    f.label = label;
    f.params = {mean, sd};
    f.param_names = {"mean", "std. dev."};
    f.estimated = 2;
    f.f = make_dist_functions(*f.info, f.params);
    for (double v : x) f.log_likelihood += log_normal_pdf(v, mean, sd);
    return f;
}

}  // namespace

st::core::Result<LimitSide> parse_limit_side(const std::string& text, const std::string& option) {
    const std::string s = to_lower_ascii(text);
    if (s == "two-sided") return LimitSide::TwoSided;
    if (s == "lower") return LimitSide::Lower;
    if (s == "upper") return LimitSide::Upper;
    return make_error(ErrorCode::InvalidArgument, option + " must be Two-sided, Lower or Upper");
}

const std::vector<std::string>& tolerance_distributions() {
    static const std::vector<std::string> keys = {"Normal", "Lognormal", "Weibull", "Power", "Cauchy", "Exponential", "Exponential2", "Gamma",
                                                  "Laplace", "LargestExtremeValue", "Pareto", "SmallestExtremeValue"};
    return keys;
}

st::core::Result<ToleranceLimits> tolerance_limits(const std::string& name, const std::vector<double>& sorted, const ToleranceSettings& st,
                                                   const st::core::JobContext& job) {
    const auto& keys = tolerance_distributions();
    const auto found = std::find_if(keys.begin(), keys.end(), [&](const std::string& k) { return to_lower_ascii(k) == to_lower_ascii(name); });
    if (found == keys.end()) return make_error(ErrorCode::InvalidArgument, "Unknown distribution for tolerance limits: " + name);
    const std::string& key = *found;
    if (sorted.size() < 5) return make_error(ErrorCode::InsufficientData, "Tolerance limits for a distribution need at least 5 observations");
    const double n = static_cast<double>(sorted.size());
    const bool two = st.side == LimitSide::TwoSided;
    const double alpha = two ? 0.5 * (1.0 - st.confidence) : 1.0 - st.confidence;
    const double p = two ? 0.5 * (1.0 + st.proportion) : st.proportion;
    ToleranceLimits out;
    out.factor = kNaN;
    out.data = sorted;
    out.fit_key = "Normal";
    const auto finish = [&](Bounds b) {
        out.lower = st.side == LimitSide::Upper || !std::isfinite(b.lower) ? kNaN : b.lower;
        out.upper = st.side == LimitSide::Lower || !std::isfinite(b.upper) ? kNaN : b.upper;
        return out;
    };
    const auto normal_bounds = [&](const std::string& label) {
        const auto s = describe_stats(out.data);
        out.factor = two ? normal_two_sided_k(n, st.proportion, st.confidence) : normal_one_sided_k(n, st.proportion, st.confidence);
        out.fit = normal_fit(out.data, s.mean, s.stddev, label);
        return Bounds{s.mean - out.factor * s.stddev, s.mean + out.factor * s.stddev};
    };
    const auto above = [&](double limit, bool strict) {
        return strict ? sorted.front() > limit : sorted.front() >= limit;
    };

    if (key == "Normal") return finish(normal_bounds("Normal"));
    if (key == "Lognormal") {
        if (!above(st.threshold, true)) return make_error(ErrorCode::InvalidArgument, "Lognormal requires values above the lower threshold");
        for (double& v : out.data) v = std::log(v - st.threshold);
        const Bounds b = normal_bounds("Lognormal");
        out.fit = {};
        CensFitSettings settings;
        settings.threshold = st.threshold;
        std::vector<CensoredObs> obs;
        for (double v : sorted) obs.push_back({v, v});
        auto fit = fit_censored_distribution("Lognormal", obs, settings, job);
        if (!fit) return fit.error();
        out.fit = std::move(*fit);
        out.fit_key = "Lognormal";
        out.fit_settings = settings;
        out.data = sorted;
        return finish({st.threshold + std::exp(b.lower), st.threshold + std::exp(b.upper)});
    }
    if (key == "Power") {
        if (!std::isfinite(st.power) || std::abs(st.power) > 50.0) return make_error(ErrorCode::InvalidArgument, "power must be a number from -50 to 50");
        const bool whole = st.power == 1.0;
        if (!whole && !above(-st.threshold, true)) {
            return make_error(ErrorCode::InvalidArgument, "The power transformation requires X + threshold to be positive");
        }
        for (double& v : out.data) v = st.power == 0.0 ? std::log(v + st.threshold) : std::pow(v + st.threshold, st.power);
        if (st.power < 0.0) std::reverse(out.data.begin(), out.data.end());
        if (is_constant(out.data) || !std::isfinite(out.data.front() + out.data.back())) {
            return make_error(ErrorCode::InvalidArgument, "The transformed values cannot be computed or are all equal");
        }
        // A decreasing transformation exchanges the two ends.
        const Bounds b = normal_bounds("Normal after transformation");
        const auto back = [&](double v) {
            if (st.power == 0.0) return std::exp(v) - st.threshold;
            if (whole) return v - st.threshold;
            if (v > 0.0) return std::pow(v, 1.0 / st.power) - st.threshold;
            out.note = "A limit of the transformed values is not positive, so there is no corresponding limit for the data.";
            return kNaN;
        };
        const Bounds x = st.power < 0.0 ? Bounds{st.side == LimitSide::Upper ? kNaN : back(b.upper), st.side == LimitSide::Lower ? kNaN : back(b.lower)}
                                        : Bounds{st.side == LimitSide::Upper ? kNaN : back(b.lower), st.side == LimitSide::Lower ? kNaN : back(b.upper)};
        return finish(x);
    }

    const std::string fit_key = key == "LargestExtremeValue" ? "ExtremeValue" : key;
    CensFitSettings settings;
    if (key == "Weibull" || key == "Exponential" || key == "Gamma") settings.threshold = st.threshold;
    if (key == "Pareto") {
        if (!(st.pareto_threshold > 0.0)) return make_error(ErrorCode::InvalidArgument, "The Pareto threshold must be positive");
        settings.threshold = st.pareto_threshold;
    }
    std::vector<CensoredObs> obs;
    for (double v : sorted) obs.push_back({v, v});
    auto fit = fit_censored_distribution(fit_key, obs, settings, job);
    if (!fit) return fit.error();
    out.fit = std::move(*fit);
    out.fit_key = fit_key;
    out.fit_settings = settings;
    if (key == "Laplace") {  // every value between the two middle ones has the same likelihood; the limits use the median
        const std::size_t half = sorted.size() / 2;
        out.fit.params[0] = sorted.size() % 2 == 1 ? sorted[half] : 0.5 * (sorted[half - 1] + sorted[half]);
        out.fit.f = make_dist_functions(*out.fit.info, out.fit.params);
    }
    const auto& par = out.fit.params;

    if (key == "Cauchy") return finish(cauchy_bounds(par[0], par[1], n, p, alpha));
    if (key == "Laplace") return finish(laplace_bounds(par[0], par[1], n, p, alpha));
    if (key == "Exponential") {
        const Bounds b = exponential_bounds(1.0 / par[0], n, p, alpha);
        return finish({st.threshold + b.lower, st.threshold + b.upper});
    }
    if (key == "Pareto") {
        const Bounds b = exponential_bounds(1.0 / par[0], n, p, alpha);
        return finish({st.pareto_threshold * std::exp(b.lower), st.pareto_threshold * std::exp(b.upper)});
    }
    if (key == "Exponential2") return finish(exponential2_bounds(par[0], 1.0 / par[1], n, p, alpha));
    if (key == "Gamma") {
        // The cube root is taken as normal, with the mean and variance it has under the fitted distribution.
        const double third = std::cbrt(par[1]);
        const double mean = third * std::exp(std::lgamma(par[0] + 1.0 / 3.0) - std::lgamma(par[0]));
        const double var = third * third * std::exp(std::lgamma(par[0] + 2.0 / 3.0) - std::lgamma(par[0])) - mean * mean;
        const double k = two ? normal_two_sided_k(n, st.proportion, st.confidence) : normal_one_sided_k(n, st.proportion, st.confidence);
        const double sd = std::sqrt(std::max(0.0, var));
        return finish({st.threshold + std::pow(std::max(0.0, mean - k * sd), 3.0), st.threshold + std::pow(mean + k * sd, 3.0)});
    }
    if (key == "LargestExtremeValue") return finish(largest_extreme_bounds(par[0], par[1], n, p, alpha));
    if (key == "SmallestExtremeValue") {
        const Bounds b = largest_extreme_bounds(-par[0], par[1], n, p, alpha);
        return finish({-b.upper, -b.lower});
    }
    // Weibull: one end of the interval with confidence 1 - 2 alpha for a percentile; two-sided, the outer ends of the
    // intervals with the full confidence for two percentiles.
    std::vector<double> logs;
    for (double v : sorted) logs.push_back(std::log(v - st.threshold));
    const double shape = par[0], mode = std::log(par[1]), conf = two ? st.confidence : 1.0 - 2.0 * alpha;
    double top = -n * std::log(1.0 / shape);
    for (double v : logs) top += (v - mode) * shape - std::exp((v - mode) * shape);
    if (!(conf > 0.0)) return make_error(ErrorCode::InvalidArgument, "Weibull bounds need a confidence level above 50%");
    Bounds b{kNaN, kNaN};
    if (st.side != LimitSide::Upper) b.lower = st.threshold + weibull_percentile_limit(logs, mode, 1.0 / shape, top, 1.0 - p, conf, true);
    if (st.side != LimitSide::Lower) b.upper = st.threshold + weibull_percentile_limit(logs, mode, 1.0 / shape, top, p, conf, false);
    return finish(b);
}

double free_proportion(double n, double depth, double confidence, LimitSide side) {
    if (side == LimitSide::TwoSided) {
        const double q = 4.0 * (n - depth + 0.5) / st::math::chi2_quantile(confidence, 4.0 * depth);
        return std::max(0.0, (q - 1.0) / (q + 1.0));
    }
    // The coverage of a bound at the d-th largest value has a beta distribution.
    return boost::math::quantile(boost::math::beta_distribution<double>(n - depth + 1.0, depth), 1.0 - confidence);
}

double free_confidence(double n, double depth, double proportion, LimitSide side) {
    if (side == LimitSide::TwoSided) {
        return st::math::chi2_cdf(4.0 * (n - depth + 0.5) * (1.0 - proportion) / (1.0 + proportion), 4.0 * depth);
    }
    return boost::math::cdf(boost::math::complement(boost::math::beta_distribution<double>(n - depth + 1.0, depth), proportion));
}

// --- Panes -------------------------------------------------------------------

using namespace st::engine;

namespace {

std::vector<std::string> sides(bool automatic) {
    std::vector<std::string> s = {"Two-sided", "Lower", "Upper"};
    if (automatic) s.insert(s.begin(), "Auto");
    return s;
}

struct FreeLimits {
    double lower{kNaN}, upper{kNaN}, confidence{0.0}, proportion{0.0};
};

// The confidence is given, or the proportion when from_proportion.
st::core::Result<FreeLimits> free_limits(const std::vector<double>& sorted, int depth, LimitSide side, double confidence, double proportion, bool from_proportion) {
    const auto d = static_cast<std::size_t>(std::max(1, depth));
    if (d > sorted.size() || (side == LimitSide::TwoSided && 2 * d > sorted.size())) {
        return make_error(ErrorCode::InvalidArgument, "The interval depth is too large for " + std::to_string(sorted.size()) + " observations");
    }
    const double n = static_cast<double>(sorted.size()), k = static_cast<double>(d);
    FreeLimits f;
    f.confidence = from_proportion ? free_confidence(n, k, proportion, side) : confidence;
    f.proportion = from_proportion ? proportion : free_proportion(n, k, confidence, side);
    if (side != LimitSide::Upper) f.lower = sorted[d - 1];
    if (side != LimitSide::Lower) f.upper = sorted[sorted.size() - d];
    return f;
}

void add_limit_rows(TableOutput& t, LimitSide side, double lower, double upper) {
    if (side != LimitSide::Upper) t.rows.push_back({"Lower tolerance limit", num_cell(lower)});
    if (side != LimitSide::Lower) t.rows.push_back({"Upper tolerance limit", num_cell(upper)});
}

const char* side_name(LimitSide side) {
    return side == LimitSide::TwoSided ? "Two-sided" : side == LimitSide::Lower ? "Lower" : "Upper";
}

}  // namespace

std::vector<OptionSpec> tolerance_options() {
    std::vector<std::string> choices = {"Nonparametric", "NonparametricConfidence", "NonparametricProportion"};
    append(choices, tolerance_distributions());
    return {
        {"distribution", "Distribution or method", OptionKind::Enum, "Nonparametric", 0.0, 0.0, false, std::move(choices),
         "Nonparametric: order statistics that reach both percentages. NonparametricConfidence, NonparametricProportion: limits at the interval depth, "
         "with the proportion they contain at the given confidence, or the reverse. Power: normal after a power transformation"},
        {"limit_type", "Limits", OptionKind::Enum, "Auto", 0.0, 0.0, false, sides(true), "Not for Nonparametric. Auto: two-sided, or a lower bound when Two-sided interval is off"},
        {"interval_depth", "Interval depth", OptionKind::Int, 1, 1.0, 1000000.0, true, {}, "Nonparametric methods with a given confidence or proportion: 1 = smallest and largest value"},
        {"threshold", "Lower threshold", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Lognormal, Weibull, Exponential, Gamma; added to the data before a power transformation"},
        {"pareto_threshold", "Lower threshold (Pareto)", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Smallest possible value of a Pareto distribution"},
        {"power", "Power", OptionKind::Double, 1.0, -50.0, 50.0, true, {}, "Power transformation; 0 = logarithm"},
        {"lsl", "Lower specification limit", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Drawn on the plots of a distribution"},
        {"nominal", "Nominal", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Drawn on the plots of a distribution"},
        {"usl", "Upper specification limit", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Drawn on the plots of a distribution"},
        {"specific_pvalues", "Calculate distribution-specific P-values", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Goodness-of-Fit Tests"},
        {"gof_simulations", "Simulated samples for P-values", OptionKind::Int, 0, 0.0, 10000.0, true, {}, "Goodness-of-Fit Tests; 0 = none, 1000 is a usual choice"},
        {"seed", "Random seed", OptionKind::Int, 12345, 1.0, 2147483647.0, true, {}, "Seed of the simulation"}};
}

st::core::Result<ProcedureOutput> run_tolerance(const st::model::DataBook& databook, const ProcedureRequest& request, const NumericColumnData& data,
                                                const st::core::JobContext& job) {
    const auto sorted = st::math::clean_and_sort(data.values);
    const std::string method = request.option_str("distribution", "Nonparametric"), low = to_lower_ascii(method);
    const bool by_proportion = low == "nonparametricproportion", free = by_proportion || low == "nonparametricconfidence";
    ToleranceSettings settings;
    settings.confidence = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));
    settings.proportion = normalize_conf_level(request.option_double("proportion", 95.0));
    settings.threshold = request.option_double("threshold", 0.0);
    settings.pareto_threshold = request.option_double("pareto_threshold", 1.0);
    settings.power = request.option_double("power", 1.0);
    if (!std::isfinite(settings.threshold) || !std::isfinite(settings.pareto_threshold)) {
        return make_error(ErrorCode::InvalidArgument, "The threshold must be a number");
    }
    std::string type = request.option_str("limit_type", "Auto");
    if (to_lower_ascii(type) == "auto") type = request.option_bool("two_sided", true) ? "Two-sided" : "Lower";
    const auto side = parse_limit_side(type, "limit_type");
    if (!side) return side.error();
    settings.side = *side;

    ToleranceLimits limits;
    if (free) {
        const auto f = free_limits(sorted, request.option_int("interval_depth", 1), *side, settings.confidence, settings.proportion, by_proportion);
        if (!f) return f.error();
        limits.lower = f->lower;
        limits.upper = f->upper;
        limits.factor = kNaN;
        settings.confidence = f->confidence;
        settings.proportion = f->proportion;
    } else {
        if (is_constant(sorted)) return make_error(ErrorCode::InvalidArgument, "All values of " + data.name + " are equal");
        auto r = tolerance_limits(method, sorted, settings, job);
        if (!r) return r.error();
        limits = std::move(*r);
    }
    const std::string name = free ? "Distribution-Free" : limits.fit.label;

    ProcedureOutput out;
    out.procedure_id = "TOLERANCE";
    out.title = name + " Tolerance Limits - " + data.name;
    if (std::isfinite(limits.lower)) out.scalars["lower_limit"] = limits.lower;
    if (std::isfinite(limits.upper)) out.scalars["upper_limit"] = limits.upper;
    if (std::isfinite(limits.factor)) out.scalars["k_factor"] = limits.factor;
    out.scalars["achieved_conf"] = settings.confidence;
    out.scalars["achieved_proportion"] = settings.proportion;
    if (!limits.note.empty()) out.warnings.push_back(limits.note);
    if (request.output_enabled("limits")) {
        TableOutput t;
        t.key = "limits";
        t.title = name + " Tolerance Limits";
        t.headers = {"Item", "Value"};
        t.rows = {{"Sample size (n)", static_cast<std::int64_t>(sorted.size())}};
        for (std::size_t j = 0; j < limits.fit.params.size(); ++j) t.rows.push_back({limits.fit.param_names[j], limits.fit.params[j]});
        if (low == "power") t.rows.push_back({"Power", settings.power});
        if (free) t.rows.push_back({"Interval depth", static_cast<std::int64_t>(std::max(1, request.option_int("interval_depth", 1)))});
        t.rows.push_back({"Confidence (%)", 100.0 * settings.confidence});
        t.rows.push_back({"Proportion of the population (%)", 100.0 * settings.proportion});
        t.rows.push_back({"Type", side_name(*side)});
        if (std::isfinite(limits.factor)) t.rows.push_back({"Factor K", limits.factor});
        add_limit_rows(t, *side, limits.lower, limits.upper);
        if (low == "gamma" || low == "laplace" || low == "weibull" || low == "exponential2") t.footnotes.push_back("The limits are approximate.");
        if (low == "exponential2" && *side != LimitSide::Upper) {
            const double n = static_cast<double>(limits.data.size()), a = 1.0 - settings.confidence, p = settings.proportion;
            const bool two = *side == LimitSide::TwoSided;
            if (n * std::log(two ? 0.5 * (1.0 + p) : p) < std::log(two ? 0.5 * a : a)) {
                t.footnotes.push_back("For this sample size the formula of the lower limit is conservative: the limit is lower than the confidence level requires.");
            }
        }
        if (low == "lognormal") t.footnotes.push_back("The limits use the mean and the standard deviation (divisor n - 1) of the logarithms.");
        out.tables.push_back(std::move(t));
    }

    const auto lines = [&](PlotSpec& p, bool horizontal) {
        const auto line = [&](double v, const char* label, const char* color, const char* style) {
            if (std::isfinite(v)) p.ref_lines.push_back({horizontal, v, label, color, style});
        };
        line(limits.lower, "LTL", "#DC2626", "dash");
        line(limits.upper, "UTL", "#DC2626", "dash");
        line(optional_double(request, "lsl").value_or(kNaN), "LSL", "#475569", "solid");
        line(optional_double(request, "nominal").value_or(kNaN), "Nominal", "#475569", "dot");
        line(optional_double(request, "usl").value_or(kNaN), "USL", "#475569", "solid");
    };
    if (request.output_enabled("plot")) {
        std::vector<NamedDist> dists;
        if (!free) {
            NamedDist d{name, limits.fit.f, false};
            if (low == "power") {  // back to the metric of the data
                const auto pdf = limits.fit.f.pdf;
                const double p = settings.power, shift = settings.threshold;
                d.f.pdf = [pdf, p, shift](double x) {
                    const double u = x + shift;
                    if (p == 1.0) return pdf(u);
                    if (!(u > 0.0)) return 0.0;
                    return p == 0.0 ? pdf(std::log(u)) / u : pdf(std::pow(u, p)) * std::abs(p) * std::pow(u, p - 1.0);
                };
            }
            dists.push_back(std::move(d));
        }
        auto p = frequency_histogram(sorted, dists, request, "plot", data.name);
        if (!p) return p.error();
        p->title = name + " Tolerance Limits - " + data.name;
        if (p->kind == PlotKind::Histogram) lines(*p, false);
        else p->subtitle = "Limits: " + fmt_num(limits.lower) + " to " + fmt_num(limits.upper);  // the bars have a category axis
        out.plots.push_back(std::move(*p));
    }
    if (request.output_enabled("normality", false)) out.tables.push_back(normality_table(low == "power" ? limits.data : data.values, data.name, false, &out.scalars));
    if (!free && request.output_enabled("qq_plot")) {
        std::vector<double> prob;
        for (std::size_t i = 0; i < limits.data.size(); ++i) prob.push_back((static_cast<double>(i) + 0.5) / static_cast<double>(limits.data.size()));
        out.plots.push_back(quantile_quantile_plot(limits.data, prob, {name, limits.fit.f, false}, low == "power" ? "Transformed " + data.name : data.name));
    }
    if (!free) {
        std::vector<CensoredObs> obs;
        for (double v : limits.data) obs.push_back({v, v});
        const auto g = add_goodness_of_fit(out, request, obs, data.name, {limits.fit}, {limits.fit_key}, limits.fit_settings, CensorType::Random, job);
        if (!g) return g.error();
    }
    if (request.output_enabled("run_chart", false)) {
        const std::string label = request.input_str("Labels");
        const auto* column = label.empty() ? nullptr : databook.resolve_column(label);
        if (!label.empty() && !column) return make_error(ErrorCode::InvalidArgument, "Unknown column: " + label);
        out.plots.push_back(tolerance_run_chart(data, column));
        lines(out.plots.back(), true);
    }
    const auto shown = [](double v) { return std::isfinite(v) ? fmt_num(v) : std::string("not computable"); };
    out.analysis_summary = name + " tolerance limits (" + fmt_num(100.0 * settings.confidence) + "% confidence, " + fmt_num(100.0 * settings.proportion) +
                           "% of the population):" + (*side == LimitSide::Upper ? "" : " lower " + shown(limits.lower)) +
                           (*side == LimitSide::TwoSided ? "," : "") + (*side == LimitSide::Lower ? "" : " upper " + shown(limits.upper)) + ".";
    return out;
}

PlotSpec tolerance_run_chart(const NumericColumnData& data, const st::model::Column* labels) {
    std::vector<double> row;
    for (std::size_t r : data.row_indices) row.push_back(static_cast<double>(r + 1));
    PlotSpec p;
    p.key = "run_chart";
    p.title = "Run Chart - " + data.name;
    p.kind = PlotKind::Line;
    p.x_label = "Row";
    p.y_label = data.name;
    p.series.push_back(curve(data.name, std::move(row), data.values, palette_color(0)));
    p.series.back().show_markers = true;
    if (labels) {
        for (std::size_t r : data.row_indices) p.series.back().labels.push_back(r < labels->size() && !labels->is_missing(r) ? labels->as_string(r) : "");
    }
    return p;
}

std::vector<OptionSpec> tolerance_pane_options() {
    return {{"tolerance_confidence", "Confidence level (%) (tolerance limits)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Tolerance limits of the population"},
            {"tolerance_proportion", "Population proportion (%) (tolerance limits)", OptionKind::Double, 99.73, 50.0, 99.9999, true, {}, "Part of the population between the limits"},
            {"tolerance_type", "Limits (tolerance limits)", OptionKind::Enum, "Two-sided", 0.0, 0.0, false, sides(false), ""},
            {"tolerance_input", "Input (distribution-free limits)", OptionKind::Enum, "Confidence", 0.0, 0.0, false, {"Confidence", "Proportion"},
             "Which of the two percentages is given; the other one is calculated"},
            {"interval_depth", "Interval depth (distribution-free limits)", OptionKind::Int, 1, 1.0, 1000000.0, true, {}, "1 = smallest and largest value"}};
}

std::vector<OutputPaneSpec> tolerance_panes() {
    return {{"normal_tolerance", "Normal Tolerance Limits", OutputKind::Table, false, {}},
            {"free_tolerance", "Distribution-Free Tolerance Limits", OutputKind::Table, false, {}}};
}

st::core::Result<bool> add_tolerance_panes(ProcedureOutput& out, const ProcedureRequest& request, const std::vector<double>& sorted, const std::string& name) {
    const bool normal = request.output_enabled("normal_tolerance", false), free = request.output_enabled("free_tolerance", false);
    if (!normal && !free) return true;
    const double conf = normalize_conf_level(request.option_double("tolerance_confidence", 95.0));
    const double prop = normalize_conf_level(request.option_double("tolerance_proportion", 99.73));
    const auto side = parse_limit_side(request.option_str("tolerance_type", "Two-sided"), "tolerance_type");
    if (!side) return side.error();
    const std::string input = to_lower_ascii(request.option_str("tolerance_input", "Confidence"));
    if (input != "confidence" && input != "proportion") return make_error(ErrorCode::InvalidArgument, "tolerance_input must be Confidence or Proportion");
    const auto n = static_cast<std::int64_t>(sorted.size());
    if (normal) {
        const auto s = describe_stats(sorted);
        const double k = *side == LimitSide::TwoSided ? normal_two_sided_k(static_cast<double>(n), prop, conf) : normal_one_sided_k(static_cast<double>(n), prop, conf);
        TableOutput t;
        t.key = "normal_tolerance";
        t.title = "Normal Tolerance Limits for " + name;
        t.headers = {"Item", "Value"};
        t.rows = {{"Sample size (n)", n}, {"Mean", s.mean}, {"Sigma", s.stddev}, {"Confidence (%)", 100.0 * conf},
                  {"Proportion of the population (%)", 100.0 * prop}, {"Type", side_name(*side)}, {"Factor K", k}};
        add_limit_rows(t, *side, s.mean - k * s.stddev, s.mean + k * s.stddev);
        out.scalars["tolerance_k"] = k;
        if (*side != LimitSide::Upper) out.scalars["tolerance_lower"] = s.mean - k * s.stddev;
        if (*side != LimitSide::Lower) out.scalars["tolerance_upper"] = s.mean + k * s.stddev;
        out.tables.push_back(std::move(t));
    }
    if (free) {
        const auto f = free_limits(sorted, request.option_int("interval_depth", 1), *side, conf, prop, input == "proportion");
        if (!f) return f.error();
        TableOutput t;
        t.key = "free_tolerance";
        t.title = "Distribution-Free Tolerance Limits for " + name;
        t.headers = {"Item", "Value"};
        t.rows = {{"Sample size (n)", n}, {"Interval depth", static_cast<std::int64_t>(std::max(1, request.option_int("interval_depth", 1)))},
                  {"Confidence (%)", 100.0 * f->confidence}, {"Proportion of the population (%)", 100.0 * f->proportion}, {"Type", side_name(*side)}};
        add_limit_rows(t, *side, f->lower, f->upper);
        out.scalars["free_tolerance_confidence"] = f->confidence;
        out.scalars["free_tolerance_proportion"] = f->proportion;
        out.tables.push_back(std::move(t));
    }
    return true;
}

}  // namespace st::proc::detail
