#include "spc_common.hpp"
#include "spc_distribution.hpp"

#include "st/math/goodness_of_fit.hpp"
#include "st/math/linalg.hpp"
#include "st/math/optimize.hpp"

#include <array>
#include <cmath>
#include <functional>
#include <numbers>
#include <numeric>
#include <random>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

struct SpecLimits {
    std::optional<double> lsl, usl, target;
};

// Capability options shared by the individuals and the grouped procedure.
struct CapabilityOptions {
    SpecLimits spec;
    SpcDist kind{SpcDist::Normal};
    std::string distribution;
    bool percentiles{false};     // non-normal indices from distances between percentiles, not Z-scores
    double k{6.0};               // sigma limits of the indices
    std::string limits;          // TwoSided, LowerBound or None
    double confidence{95.0};
    bool bootstrap{false};
    int samples{1000};
    uint64_t seed{42};
    std::string transformation;  // None, Logarithm, Power or BoxCox
    double power{0.5};
    double threshold{0.0};
    bool estimate_threshold{false};
    std::vector<double> fixed_params;  // empty when the parameters are estimated
    double shift{1.5};                 // drift allowed for in the sigma quality level
    bool vertical{false};              // probability plot with the fitted distribution on the Y axis
    bool fitted_line{true};
    double tolerance_confidence{95.0};
    double tolerance_population{99.0};
    int depth{1};
    bool free_from_population{false};
    bool compare{false};
    std::string compare_set;
    std::string compare_sort;
    bool pearson{false};
    bool specific_p{false};
    bool chart_runs{true};
    std::string short_term;
    std::string bias;            // None, ShortTerm or All

    [[nodiscard]] bool normal() const { return kind == SpcDist::Normal; }
    [[nodiscard]] bool fixed() const { return !fixed_params.empty(); }
};

const std::vector<std::string> kGofNames = {"AndersonDarling", "Likelihood", "ChiSquared", "KolmogorovSmirnov", "Kuiper", "CramerVonMises", "Watson"};
const std::vector<std::string> kLimitTypes = {"TwoSided", "LowerBound", "None"};
const std::vector<std::string> kBiasChoices = {"None", "ShortTerm", "All"};

std::vector<OptionSpec> capability_option_specs(const OptionSpec& short_term, const char* bias_default) {
    return {
        {"LSL", "Lower Spec Limit (LSL)", OptionKind::String, "", 0.0, 0.0, false, {}, "Lower specification limit (leave blank if one-sided)."},
        {"USL", "Upper Spec Limit (USL)", OptionKind::String, "", 0.0, 0.0, false, {}, "Upper specification limit (leave blank if one-sided)."},
        {"Target", "Target / Nominal (optional)", OptionKind::String, "", 0.0, 0.0, false, {},
         "Nominal value for Cpm, CCpk, Cpc and K; midway between the limits when blank."},
        short_term,
        {"BiasCorrection", "Bias Correction of Sigma", OptionKind::Enum, bias_default, 0.0, 0.0, false, kBiasChoices,
         "ShortTerm: for the short-term sigma only. All: for the long-term sigma too. Estimates from ranges are always unbiased."},
        {"Distribution", "Distribution", OptionKind::Enum, "Normal", 0.0, 0.0, false, spc_distribution_names(),
         "Fitted by maximum likelihood. Short-term capability is only defined for the normal distribution."},
        {"NonNormalIndices", "Indices for Non-Normal Data", OptionKind::Enum, "ZScores", 0.0, 0.0, false, {"ZScores", "Percentiles"},
         "ZScores: normal Z-values with the same fraction beyond the limits. Percentiles: distances between percentiles replace multiples of sigma."},
        {"DataTransformation", "Data Transformation", OptionKind::Enum, "None", 0.0, 0.0, false, kTransformations,
         "Applied to the data and the limits before the distribution is fitted."},
        {"Power", "Power", OptionKind::Double, 0.5, -10.0, 10.0, true, {}, "Used when DataTransformation = Power."},
        {"LowerThreshold", "Lower Threshold", OptionKind::Double, 0.0, 0.0, 0.0, false, {},
         "Subtracted from the data before a transformation, and lower end of the distributions of positive data."},
        {"EstimateThreshold", "Estimate the Lower Threshold", OptionKind::Bool, false, 0.0, 0.0, false, {},
         "By maximum likelihood together with the other parameters: Exponential, Gamma, HalfNormal, Loglogistic, Lognormal, Maxwell, Rayleigh and Weibull."},
        {"DistributionParameters", "Fixed Distribution Parameters", OptionKind::String, "", 0.0, 0.0, false, {},
         "Known values in the order shown in the analysis summary, for example 250, 10 for the mean and sigma of a normal distribution. Blank: estimated."},
        {"SigmaLimits", "Indices Based On (sigma)", OptionKind::Double, 6.0, 1.0, 20.0, true, {}, "Multiple k of sigma in Cp and Cpk; usually 6."},
        {"SigmaShift", "Allow for a 1.5 Sigma Shift", OptionKind::Bool, true, 0.0, 0.0, false, {},
         "Adds 1.5 to Z in the Sigma Quality Level."},
        {"ConfidenceLimits", "Confidence Limits", OptionKind::Enum, "TwoSided", 0.0, 0.0, false, kLimitTypes,
         "Two-sided intervals or one-sided lower bounds for the indices."},
        {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Level of the confidence limits."},
        {"IntervalMethod", "Method for Confidence Limits", OptionKind::Enum, "Auto", 0.0, 0.0, false, {"Auto", "Formula", "Bootstrap"},
         "Formula: assumes normal data. Bootstrap: percentiles over resampled data, for any distribution. Auto: formula for normal, bootstrap otherwise."},
        {"BootstrapSamples", "Number of Bootstrap Samples", OptionKind::Int, 1000, 100.0, 100000.0, true, {}, "Resampled data sets."},
        {"Seed", "Random Seed", OptionKind::Int, 42, 0.0, 2147483647.0, true, {}, "The same seed gives the same bootstrap limits."},
        {"PlotDirection", "Probability Plot: Fitted Distribution On", OptionKind::Enum, "Horizontal", 0.0, 0.0, false, {"Horizontal", "Vertical"},
         "Axis for the percentiles of the fitted distribution."},
        {"FittedLine", "Probability Plot: Show Line", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Diagonal on which the points of a perfect fit lie."},
        {"ToleranceConfidence", "Tolerance Limits: Confidence (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level of the tolerance limits."},
        {"TolerancePopulation", "Tolerance Limits: Population (%)", OptionKind::Double, 99.0, 1.0, 99.9999, true, {},
         "Percentage of the population that the normal tolerance limits enclose."},
        {"IntervalDepth", "Distribution-Free Limits: Depth", OptionKind::Int, 1, 1.0, 1000.0, true, {},
         "k for limits at the k-th smallest and k-th largest value."},
        {"DistributionFreeInput", "Distribution-Free Limits: Given", OptionKind::Enum, "Confidence", 0.0, 0.0, false, {"Confidence", "Population"},
         "Which of the two percentages is given; the other one is calculated."},
        {"CompareDistributions", "Compare Alternative Distributions", OptionKind::Bool, false, 0.0, 0.0, false, {},
         "Fits several distributions and sorts them by goodness of fit."},
        {"CompareSet", "Distributions to Compare", OptionKind::Enum, "MostCommon", 0.0, 0.0, false, {"MostCommon", "LocationScale", "Threshold", "All"},
         "Threshold: distributions with an estimated lower threshold."},
        {"CompareSort", "Sort Distributions By", OptionKind::Enum, "AndersonDarling", 0.0, 0.0, false, kGofNames, "Statistic for the order of the table."},
        {"PearsonIndices", "Indices from a Pearson Curve", OptionKind::Bool, false, 0.0, 0.0, false, {},
         "Cp(q) and related indices from the quantiles of the Pearson curve with the skewness and kurtosis of the data."},
        {"SpecificPValues", "Distribution-Specific P-Values", OptionKind::Bool, false, 0.0, 0.0, false, {},
         "Goodness-of-fit P-values made for estimated parameters; available for the normal distribution."},
        {"ChartRunsRules", "Control Charts: Apply Runs Rules", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Flag unusual patterns within the limits."}
    };
}

CapabilityOptions read_capability_options(const ProcedureRequest& req, OptionReader& opt, const OptionSpec& short_term, const char* bias_default) {
    CapabilityOptions o;
    o.spec = {opt.optional("LSL"), opt.optional("USL"), opt.optional("Target")};
    if (!o.spec.lsl && !o.spec.usl) opt.fail("Specify at least one of LSL or USL.");
    if (o.spec.lsl && o.spec.usl && *o.spec.usl <= *o.spec.lsl) opt.fail("USL must be greater than LSL.");
    o.distribution = opt.choice("Distribution", "Normal", spc_distribution_names());
    o.kind = spc_distribution_from_name(o.distribution);
    o.percentiles = opt.choice("NonNormalIndices", "ZScores", {"ZScores", "Percentiles"}) == "Percentiles";
    o.k = opt.number("SigmaLimits", 6.0, 1.0, 20.0);
    o.limits = opt.choice("ConfidenceLimits", "TwoSided", kLimitTypes);
    o.confidence = opt.number("Confidence", 95.0, 50.0, 99.99);
    const std::string method = opt.choice("IntervalMethod", "Auto", {"Auto", "Formula", "Bootstrap"});
    o.bootstrap = method == "Bootstrap" || (method == "Auto" && !o.normal());
    o.samples = opt.integer("BootstrapSamples", 1000, 100, 100000);
    o.seed = static_cast<uint64_t>(opt.integer("Seed", 42, 0, 2147483647));
    o.transformation = opt.choice("DataTransformation", "None", kTransformations);
    o.power = opt.number("Power", 0.5, -10.0, 10.0);
    o.threshold = opt.optional("LowerThreshold").value_or(0.0);
    o.short_term = opt.choice(short_term.key, short_term.default_value.get<std::string>(), short_term.enum_choices);
    o.bias = opt.choice("BiasCorrection", bias_default, kBiasChoices);
    o.estimate_threshold = opt.flag("EstimateThreshold", false);
    if (const std::string text = option_text(req, "DistributionParameters"); text.find_first_not_of(" ,;\t") != std::string::npos) {
        o.fixed_params = parse_distribution_params("DistributionParameters", text, o.kind, opt);
    }
    if (o.estimate_threshold && !spc_distribution_info(o.kind).threshold) opt.fail("The threshold of the " + o.distribution + " distribution cannot be estimated.");
    if (o.estimate_threshold && o.fixed()) opt.fail("With fixed distribution parameters, enter the lower threshold instead of estimating it.");
    if (o.estimate_threshold && o.transformation != "None") opt.fail("The threshold cannot be estimated for transformed data.");
    if (o.estimate_threshold && o.threshold != 0.0) opt.fail("Either enter the lower threshold or estimate it, not both.");
    o.shift = opt.flag("SigmaShift", true) ? 1.5 : 0.0;
    o.vertical = opt.choice("PlotDirection", "Horizontal", {"Horizontal", "Vertical"}) == "Vertical";
    o.fitted_line = opt.flag("FittedLine", true);
    o.tolerance_confidence = opt.number("ToleranceConfidence", 95.0, 50.0, 99.99);
    o.tolerance_population = opt.number("TolerancePopulation", 99.0, 1.0, 99.9999);
    o.depth = opt.integer("IntervalDepth", 1, 1, 1000);
    o.free_from_population = opt.choice("DistributionFreeInput", "Confidence", {"Confidence", "Population"}) == "Population";
    o.compare = opt.flag("CompareDistributions", false);
    o.compare_set = opt.choice("CompareSet", "MostCommon", {"MostCommon", "LocationScale", "Threshold", "All"});
    o.compare_sort = opt.choice("CompareSort", "AndersonDarling", kGofNames);
    o.pearson = opt.flag("PearsonIndices", false);
    o.specific_p = opt.flag("SpecificPValues", false);
    o.chart_runs = opt.flag("ChartRunsRules", true);
    return o;
}

enum CapabilityIndex : size_t { kCp, kCpk, kCCpk, kPp, kPpk, kCpm, kCpc, kDpm, kIndexCount };
constexpr std::array<const char*, kIndexCount> kIndexNames = {"Cp", "Cpk", "CCpk", "Pp", "Ppk", "Cpm", "Cpc", "DPM"};
using Indices = std::array<double, kIndexCount>;

// A data set, original or resampled, with its short-term statistics.
struct CapabilitySample {
    std::vector<double> x;
    double short_mean{kNaN};
    double sigma_within{kNaN};
};

struct CapabilityEstimate {
    Indices index{};
    std::vector<double> params;  // of the long-term distribution; mean and sigma when normal
    SpcDistribution fit;
    double centre{kNaN};         // mean, or median of a non-normal distribution
    double z_lower{kNaN}, z_upper{kNaN};
    double p_below{0.0}, p_above{0.0};
    double low{kNaN}, high{kNaN};  // equivalent sigma limits
    std::vector<std::string> param_names;
};

double min_defined(double a, double b) { return std::isnan(a) ? b : (std::isnan(b) ? a : std::min(a, b)); }

// All indices of one sample. `spec` is on the scale of the data.
Result<CapabilityEstimate> estimate_capability(const CapabilitySample& s, const SpecLimits& spec, const CapabilityOptions& o) {
    CapabilityEstimate e;
    e.index.fill(kNaN);
    const double half = 0.5 * o.k;
    const bool both = spec.lsl && spec.usl;
    const double n = static_cast<double>(s.x.size());
    double width = kNaN;  // of the interval that stands for k sigma
    if (o.normal()) {
        double mean = 0.0, ss = 0.0;
        for (double v : s.x) mean += v / n;
        for (double v : s.x) ss += (v - mean) * (v - mean);
        double sigma = std::sqrt(ss / (n - 1.0));
        if (o.bias == "All") sigma /= const_c4(static_cast<int>(std::min(n, 1e9)));
        if (!std::isfinite(mean) || !std::isfinite(sigma)) {
            return st::core::make_error(ErrorCode::InvalidArgument, "The data values are too large to compute a standard deviation.");
        }
        if (!(sigma > 0.0)) {
            return st::core::make_error(ErrorCode::InsufficientData, "All values are equal, so capability indices cannot be computed.");
        }
        double short_mean = s.short_mean;
        if (o.fixed()) {
            mean = short_mean = o.fixed_params[0];
            sigma = o.fixed_params[1];
        }
        e.params = {mean, sigma};
        e.centre = mean;
        if (spec.lsl) e.z_lower = (mean - *spec.lsl) / sigma;
        if (spec.usl) e.z_upper = (*spec.usl - mean) / sigma;
        e.low = mean - half * sigma;
        e.high = mean + half * sigma;
        width = o.k * sigma;

        if (s.sigma_within > 0.0 && std::isfinite(s.sigma_within)) {
            const double unit = half * s.sigma_within;
            const double cpl = spec.lsl ? (short_mean - *spec.lsl) / unit : kNaN;
            const double cpu = spec.usl ? (*spec.usl - short_mean) / unit : kNaN;
            e.index[kCpk] = min_defined(cpl, cpu);
            if (both) {
                const double t = spec.target.value_or(0.5 * (*spec.lsl + *spec.usl));
                e.index[kCp] = (*spec.usl - *spec.lsl) / (2.0 * unit);
                e.index[kCCpk] = std::min(*spec.usl - t, t - *spec.lsl) / unit;
            }
        }
    } else {
        if (o.fixed()) {
            e.fit = {o.kind, o.fixed_params, 0.0, 0.0};
        } else {
            auto fit = o.estimate_threshold ? fit_with_threshold(o.kind, s.x) : fit_spc_distribution(o.kind, s.x);
            if (!fit) return fit.error();
            e.fit = *fit;
        }
        e.params = e.fit.params;
        e.centre = e.fit.quantile(0.5);
        e.low = e.fit.from_z(-half);
        e.high = e.fit.from_z(half);
        width = e.high - e.low;
    }
    if (o.normal()) e.fit = {SpcDist::Normal, e.params, 0.0, 0.0};
    e.param_names = spc_distribution_info(o.kind).params;
    if (spec.lsl) e.p_below = e.fit.cdf(*spec.lsl);
    if (spec.usl) e.p_above = e.fit.sf(*spec.usl);
    e.index[kDpm] = 1e6 * std::min(1.0, e.p_below + e.p_above);
    if (!o.normal()) {
        if (spec.lsl) e.z_lower = score(e.p_below);
        if (spec.usl) e.z_upper = score(e.p_above);
    }

    const bool by_distance = o.normal() || o.percentiles;
    if (by_distance) {
        const double below = o.normal() ? half * e.params[1] : e.centre - e.low;
        const double above = o.normal() ? half * e.params[1] : e.high - e.centre;
        e.index[kPpk] = min_defined(spec.lsl ? (e.centre - *spec.lsl) / below : kNaN,
                                    spec.usl ? (*spec.usl - e.centre) / above : kNaN);
    } else {
        e.index[kPpk] = min_defined(e.z_lower, e.z_upper) / half;
    }
    if (both) {
        const double t = spec.target.value_or(0.5 * (*spec.lsl + *spec.usl));
        const double range = *spec.usl - *spec.lsl;
        if (by_distance) {
            e.index[kPp] = range / width;
            const double sigma = width / o.k;
            e.index[kCpm] = range / (o.k * std::sqrt(sigma * sigma + (e.centre - t) * (e.centre - t)));
        } else {
            e.index[kPp] = (e.z_lower + e.z_upper) / o.k;
        }
        double dev = 0.0;
        for (double v : s.x) dev += std::abs(v - t) / n;
        e.index[kCpc] = range / (o.k * std::sqrt(std::numbers::pi / 2.0) * dev);
    }
    return e;
}

struct IndexLimits {
    Indices lower{}, upper{};
    int failed{0};  // resampled data sets to which the distribution could not be fitted
};

// Limits for normal data by the formulas of the specification.
IndexLimits formula_limits(const CapabilitySample& s, const CapabilityEstimate& e, const SpecLimits& spec, const CapabilityOptions& o) {
    IndexLimits out;
    out.lower.fill(kNaN);
    out.upper.fill(kNaN);
    const double n = static_cast<double>(s.x.size());
    const double alpha = (1.0 - o.confidence / 100.0) / (o.limits == "TwoSided" ? 2.0 : 1.0);
    const auto chi_square = [&](CapabilityIndex i, double df) {
        const double low = std::sqrt(st::math::chi2_quantile(alpha, df) / df), high = std::sqrt(st::math::chi2_quantile(1.0 - alpha, df) / df);
        out.lower[i] = e.index[i] * (e.index[i] < 0.0 ? high : low);
        out.upper[i] = e.index[i] * (e.index[i] < 0.0 ? low : high);
    };
    const auto cpc = [&] {  // from the distances to the target; the parameters of the distribution play no part
        if (!spec.lsl || !spec.usl) return;
        const double t = spec.target.value_or(0.5 * (*spec.lsl + *spec.usl));
        double mean = 0.0, ss = 0.0;
        for (double v : s.x) mean += std::abs(v - t) / n;
        for (double v : s.x) ss += (std::abs(v - t) - mean) * (std::abs(v - t) - mean);
        const double rel = st::math::t_quantile(1.0 - alpha, n - 1.0) * std::sqrt(ss / (n - 1.0) / n) / mean;
        out.lower[kCpc] = e.index[kCpc] / (1.0 + rel);
        if (rel < 1.0) out.upper[kCpc] = e.index[kCpc] / (1.0 - rel);
    };
    chi_square(kCp, n - 1.0);
    if (o.fixed()) {  // only the short-term sigma is estimated
        chi_square(kCpk, n - 1.0);
        cpc();
        return out;
    }
    chi_square(kPp, n - 1.0);
    const double z = st::math::normal_quantile(1.0 - alpha);
    for (const auto i : {kCpk, kPpk}) {
        const double c = e.index[i];
        const double half_width = z * std::sqrt(4.0 / (o.k * o.k * n) + c * c / (2.0 * (n - 1.0)));
        out.lower[i] = c - half_width;
        out.upper[i] = c + half_width;
    }
    if (spec.lsl && spec.usl) {
        const double t = spec.target.value_or(0.5 * (*spec.lsl + *spec.usl));
        const double shift = (e.params[0] - t) / e.params[1], lambda = n * shift * shift;
        chi_square(kCpm, (n + lambda) * (n + lambda) / (n + 2.0 * lambda));
    }
    cpc();
    return out;
}

using Resampler = std::function<void(std::mt19937_64&, CapabilitySample&)>;

// Percentile limits: every resampled data set goes through the whole estimation again, including
// the fit of a non-normal distribution.
Result<IndexLimits> bootstrap_limits(const Resampler& resample, const SpecLimits& spec, const CapabilityOptions& o,
                                     const JobContext& job) {
    std::mt19937_64 rng(o.seed);
    std::array<std::vector<double>, kIndexCount> draws;
    IndexLimits out;
    out.lower.fill(kNaN);
    out.upper.fill(kNaN);
    CapabilitySample s;
    for (int b = 0; b < o.samples; ++b) {
        if (b % std::max(1, o.samples / 100) == 0) job.report_progress(static_cast<double>(b) / o.samples, "Bootstrap");
        job.throw_if_cancelled();
        resample(rng, s);
        const auto e = estimate_capability(s, spec, o);
        if (!e) {
            ++out.failed;
            continue;
        }
        for (size_t i = 0; i < kIndexCount; ++i) {
            if (!std::isnan(e->index[i])) draws[i].push_back(e->index[i]);
        }
    }
    const double alpha = (100.0 - o.confidence) / (o.limits == "TwoSided" ? 2.0 : 1.0);
    for (size_t i = 0; i < kIndexCount; ++i) {
        if (static_cast<double>(draws[i].size()) < 0.95 * o.samples) continue;  // the rest would not be representative
        std::sort(draws[i].begin(), draws[i].end());
        out.lower[i] = st::math::percentile_sorted(draws[i], alpha);
        out.upper[i] = st::math::percentile_sorted(draws[i], 100.0 - alpha);
    }
    return out;
}

CellValue finite_cell(double v) { return std::isfinite(v) ? CellValue{v} : CellValue{std::monostate{}}; }

// The data of one analysis; `resample` draws a new data set with its short-term statistics.
struct CapabilityStudy {
    std::string id;
    std::string title;
    std::vector<double> original;
    Transformation transformation;
    CapabilitySample sample;  // transformed
    Resampler resample;
    std::string resampling_note;
    int subgroups{0};
};

// Transformation from the options and all the data; an error when the data or limits do not allow it.
Result<Transformation> capability_transformation(const std::vector<double>& x, const CapabilityOptions& o) {
    return make_transformation(x, o.transformation, o.power, o.threshold, spc_distribution_info(o.kind).positive && !o.estimate_threshold,
                               {o.spec.lsl, o.spec.usl, o.spec.target});
}

// Ordered data against the same percentiles of the fitted distribution, in the original units.
PlotSpec probability_plot(const CapabilityStudy& study, const CapabilityEstimate& e, const CapabilityOptions& o) {
    PlotSpec plot;
    plot.key = "probability_plot";
    plot.title = "Probability Plot";
    plot.kind = PlotKind::ProbabilityPlot;
    PlotSeries points, line;
    points.name = "Data";
    points.kind = PlotKind::Scatter;
    points.color = "#2563EB";
    auto sorted = study.original;
    std::sort(sorted.begin(), sorted.end());
    const double n = static_cast<double>(sorted.size());
    for (size_t i = 0; i < sorted.size(); ++i) {
        const double q = study.transformation.inverse(e.fit.quantile((static_cast<double>(i) + 0.625) / (n + 0.25)));
        if (!std::isfinite(q)) continue;
        points.x.push_back(o.vertical ? sorted[i] : q);
        points.y.push_back(o.vertical ? q : sorted[i]);
    }
    const std::string fitted = o.distribution + " Distribution";
    plot.x_label = o.vertical ? "Data" : fitted;
    plot.y_label = o.vertical ? fitted : "Data";
    line.name = "Fitted line";
    line.kind = PlotKind::Line;
    line.color = "#DC2626";
    line.show_line = true;
    line.show_markers = false;
    if (o.fitted_line && !points.x.empty()) {
        const double lo = std::min(*std::min_element(points.x.begin(), points.x.end()), *std::min_element(points.y.begin(), points.y.end()));
        const double hi = std::max(*std::max_element(points.x.begin(), points.x.end()), *std::max_element(points.y.begin(), points.y.end()));
        line.x = line.y = {lo, hi};
    }
    plot.series.push_back(std::move(points));
    if (!line.x.empty()) plot.series.push_back(std::move(line));
    return plot;
}

// The data in row order with the target and the specification limits.
PlotSpec tolerance_chart(const CapabilityStudy& study, const SpecLimits& spec) {
    PlotSpec plot;
    plot.key = "tolerance_chart";
    plot.title = "Tolerance Chart";
    plot.kind = PlotKind::Line;
    plot.x_label = "Observation";
    plot.y_label = "Value";
    PlotSeries s;
    s.name = "Data";
    s.kind = PlotKind::Line;
    s.color = "#2563EB";
    s.show_line = true;
    s.y = study.original;
    for (size_t i = 0; i < s.y.size(); ++i) s.x.push_back(static_cast<double>(i + 1));
    plot.series.push_back(std::move(s));
    if (spec.usl) plot.ref_lines.push_back({true, *spec.usl, "USL = " + fmt_num(*spec.usl), "#DC2626", "solid"});
    if (spec.target) plot.ref_lines.push_back({true, *spec.target, "Target = " + fmt_num(*spec.target), "#16A34A", "solid"});
    if (spec.lsl) plot.ref_lines.push_back({true, *spec.lsl, "LSL = " + fmt_num(*spec.lsl), "#DC2626", "solid"});
    return plot;
}

TableOutput tolerance_table(const CapabilityStudy& study, const CapabilityOptions& o) {
    TableOutput t;
    t.key = "tolerance";
    t.title = "Tolerance Limits";
    t.headers = {"Method", "Confidence (%)", "Population (%)", "Lower Limit", "Upper Limit", "K"};
    const size_t count = study.original.size();
    const double n = static_cast<double>(count);
    const double conf = o.tolerance_confidence, population = o.tolerance_population;
    // A normal tolerance interval also holds for data that are normal after a monotone transformation.
    const bool lognormal = o.kind == SpcDist::Lognormal && !o.estimate_threshold;
    if ((o.normal() || lognormal) && !o.fixed()) {
        std::vector<double> y;
        for (double v : study.sample.x) y.push_back(lognormal ? std::log(v) : v);
        const auto s = st::math::compute_summary_stats(y);
        const double k = tolerance_factor_two_sided(n, population / 100.0, conf / 100.0);
        const auto back = [&](double v) { return finite_cell(study.transformation.inverse(lognormal ? std::exp(v) : v)); };
        t.rows.push_back({std::string(lognormal ? "Lognormal" : (study.transformation.active ? "Normal after transformation" : "Normal")), conf, population,
                          back(s.mean - k * s.stddev), back(s.mean + k * s.stddev), finite_cell(k)});
        t.footnotes.push_back("Normal limits: mean +/- K sigma with Howe's factor and Guenther's correction.");
    } else {
        t.footnotes.push_back("Normal tolerance limits do not apply to the selected distribution.");
    }
    const auto depth = static_cast<size_t>(o.depth);
    if (count >= 2 * depth) {
        auto sorted = study.original;
        std::sort(sorted.begin(), sorted.end());
        const double a = n - 2.0 * o.depth + 1.0, b = 2.0 * o.depth;  // the enclosed fraction is Beta(a, b)
        const double c = o.free_from_population ? 100.0 * st::math::beta_sf(population / 100.0, a, b) : conf;
        const double p = o.free_from_population ? population : 100.0 * st::math::beta_quantile(1.0 - conf / 100.0, a, b);
        t.rows.push_back({std::string("Distribution-free"), finite_cell(c), finite_cell(p), sorted[depth - 1], sorted[count - depth], std::monostate{}});
        t.footnotes.push_back("Distribution-free limits: interval depth = " + std::to_string(o.depth) + ".");
    } else {
        t.footnotes.push_back("Distribution-free limits need at least " + std::to_string(2 * depth) + " observations for this depth.");
    }
    return t;
}

TableOutput comparison_table(const CapabilityStudy& study, const CapabilityOptions& o, const JobContext& job) {
    TableOutput t;
    t.key = "comparison";
    t.title = "Comparison of Alternative Distributions";
    t.headers = {"Distribution", "Est. Parameters", "Log Likelihood", "Chi-Squared", "KS D", "Kuiper V", "Cramer-Von Mises W^2", "Watson U^2",
                 "A^2", "Parameters"};
    struct Entry { std::string name; double key; std::vector<CellValue> row; };
    std::vector<Entry> entries;
    std::string failed;
    // Transformed data when a transformation is chosen; `original` keeps values below a threshold visible to the fits.
    std::vector<double> x = study.sample.x;
    if (!study.transformation.active) x = study.original;
    const auto add = [&](const SpcDistInfo& info, bool threshold) {
        job.throw_if_cancelled();
        std::string name = info.name;
        if (threshold) name += " (" + std::to_string(info.params.size() + 1) + "-parameter)";
        std::vector<double> data = x;
        if (!threshold && info.positive && !study.transformation.active) for (double& v : data) v -= o.threshold;
        const auto fit = threshold ? fit_with_threshold(info.kind, data) : fit_spc_distribution(info.kind, data);
        if (!fit) {
            failed += (failed.empty() ? "" : ", ") + name;
            return;
        }
        const auto g = goodness_of_fit(*fit, data);
        const std::array<double, 7> value = {g.anderson, -fit->log_likelihood, g.chi2, g.ks, g.kuiper, g.cramer, g.watson};
        const auto at = static_cast<size_t>(std::find(kGofNames.begin(), kGofNames.end(), o.compare_sort) - kGofNames.begin());
        std::string params = fit->describe();
        if (threshold) params += ", threshold=" + fmt_num(fit->threshold, 6);
        entries.push_back({name, std::isfinite(value[at]) ? value[at] : kInf,
                           {name, static_cast<int64_t>(fit->estimated() + (threshold ? 1 : 0)), finite_cell(fit->log_likelihood), finite_cell(g.chi2),
                            finite_cell(g.ks), finite_cell(g.kuiper), finite_cell(g.cramer), finite_cell(g.watson), finite_cell(g.anderson), params}});
    };
    for (const auto& info : spc_distributions()) {
        const bool location_scale = !info.positive && info.params.size() == 2;
        // The distributions that the specification selects at first
        const bool common = info.kind <= SpcDist::SmallestExtremeValue && info.kind != SpcDist::Cauchy;
        if (o.compare_set == "All" || (o.compare_set == "MostCommon" && common) ||
            (o.compare_set == "LocationScale" && location_scale)) add(info, false);
        if ((o.compare_set == "All" || o.compare_set == "Threshold") && info.threshold) add(info, true);
    }
    std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.key < b.key; });
    for (auto& e : entries) t.rows.push_back(std::move(e.row));
    t.footnotes.push_back("Sorted from best to worst by " + o.compare_sort + ". The chi-squared statistic uses equiprobable classes.");
    if (o.compare_set == "All") t.footnotes.push_back("The Johnson curve matches the first four moments; the other distributions have maximum likelihood.");
    if (study.transformation.active) t.footnotes.push_back("Fitted to the transformed data.");
    if (!failed.empty()) t.footnotes.push_back("Not possible for these data: " + failed + ".");
    return t;
}

// Tests of the selected distribution on the scale on which it was fitted.
TableOutput goodness_of_fit_table(const CapabilityStudy& study, const CapabilityEstimate& e, const CapabilityOptions& o) {
    TableOutput t;
    t.key = "goodness_of_fit";
    t.title = "Goodness-of-Fit Tests";
    t.headers = {"Test", "Statistic", "D.f.", "P-Value"};
    const size_t n = study.sample.x.size();
    const auto g = goodness_of_fit(e.fit, study.sample.x);
    const int estimated = o.fixed() ? 0 : e.fit.estimated() + (o.estimate_threshold ? 1 : 0);
    const int df = gof_classes(n) - 1 - estimated;
    const auto row = [&](const char* name, double statistic, double p) {
        t.rows.push_back({std::string(name), finite_cell(statistic), std::monostate{}, finite_cell(p)});
    };
    t.rows.push_back({std::string("Chi-Squared"), finite_cell(g.chi2), static_cast<int64_t>(std::max(df, 0)),
                      df > 0 ? finite_cell(st::math::chi2_sf(g.chi2, df)) : CellValue{std::monostate{}}});
    row("Kolmogorov-Smirnov D", g.ks, kolmogorov_p_value(g.ks, n));
    row("Kuiper V", g.kuiper, kuiper_p_value(g.kuiper, n));
    row("Cramer-Von Mises W^2", g.cramer, cramer_p_value(g.cramer, n));
    row("Watson U^2", g.watson, watson_p_value(g.watson, n));
    if (const double p = watson_p_value(g.watson, n); p > 0.25) t.rows.back()[3] = std::string("> 0.25");
    row("Anderson-Darling A^2", g.anderson, anderson_p_value(g.anderson, n));
    t.footnotes.push_back("Chi-squared: " + std::to_string(gof_classes(n)) + " equiprobable classes.");
    if (o.fixed()) return t;
    if (o.specific_p && o.normal() && n >= 8) {
        t.rows[3][3] = finite_cell(cramer_normal_p_value(g.cramer, n));
        t.rows[5][3] = finite_cell(st::math::anderson_darling_normal(study.sample.x).p_value);
        t.footnotes.push_back("W^2 and A^2: P-values for a normal distribution with estimated parameters.");
    } else if (o.specific_p) {
        t.footnotes.push_back("P-values made for a distribution with estimated parameters are only available for the normal distribution and at least 8 values.");
    }
    t.footnotes.push_back("The other P-values of statistics based on the distribution function hold for known parameters. With estimated ones "
                          "they are too large, so a poor fit can go unnoticed.");
    return t;
}

// The standard control charts of the data, from the control chart procedures: individuals and moving ranges,
// or subgroup means and ranges.
void add_control_charts(const DataBook& db, const ProcedureRequest& req, JobContext& job, bool grouped, bool runs_rules, ProcedureOutput& out) {
    ProcedureRequest chart = req;
    chart.options = nlohmann::json::object();
    chart.options["RunsRules"] = runs_rules;
    if (grouped && req.options.contains("SubgroupSize")) chart.options["SubgroupSize"] = req.options.at("SubgroupSize");
    auto charts = (grouped ? make_xbar_r_chart() : make_individuals_chart())->run(db, chart, job);
    if (!charts) return;  // no variation within subgroups or between neighbours, so there are no limits
    for (const auto& [from, to] : {std::pair{grouped ? "xbar_plot" : "i_plot", "x_chart"}, std::pair{grouped ? "r_plot" : "mr_plot", "range_chart"}}) {
        for (auto& p : charts->plots) {
            if (p.key != from) continue;
            p.key = to;
            out.plots.push_back(std::move(p));
            break;
        }
    }
    for (const auto& [from, to] : {std::pair{"violations", "x_signals"}, std::pair{grouped ? "r_violations" : "mr_violations", "range_signals"}}) {
        for (auto& table : charts->tables) {
            if (table.key != from) continue;
            table.key = to;
            out.tables.push_back(std::move(table));
            break;
        }
    }
}

// Cp(q): distances between quantiles of a Pearson curve replace multiples of sigma. Always for the original data.
TableOutput pearson_table(const CapabilityStudy& study, const CapabilityOptions& o, ProcedureOutput& out) {
    TableOutput t;
    t.key = "pearson";
    t.title = "Pearson Curve Capability Indices";
    t.headers = {"Statistic", "Value", "Specification"};
    const auto s = sample_moments(study.original);
    const double skew = s.skewness, kurt = s.kurtosis;
    if (!std::isfinite(skew) || !std::isfinite(kurt)) {
        t.summary_text = "Not available: the skewness and kurtosis cannot be computed for these data.";
        return t;
    }
    t.rows.push_back({std::string("Skewness"), skew, std::monostate{}});
    t.rows.push_back({std::string("Kurtosis"), kurt, std::monostate{}});
    if (std::abs(skew) > 4.0 || kurt < -1.4 || kurt > 36.6) {
        t.summary_text = "Not available: indices are only computed for a skewness from -4 to 4 and a kurtosis from -1.4 to 36.6.";
        return t;
    }
    const double tail = st::math::normal_cdf(-0.5 * o.k);
    const auto q = pearson_quantiles(skew, kurt, {tail, 0.5, 1.0 - tail});
    if (!q || !std::isfinite((*q)[0]) || !std::isfinite((*q)[2])) {
        t.summary_text = "Not available: no Pearson curve has this skewness and kurtosis.";
        return t;
    }
    const double low = s.mean + s.sd * (*q)[0], median = s.mean + s.sd * (*q)[1], high = s.mean + s.sd * (*q)[2];
    const auto spec = [](const std::optional<double>& v) { return v ? CellValue{*v} : CellValue{std::monostate{}}; };
    t.rows.push_back({"Percentile " + fmt_num(100.0 * (1.0 - tail), 6), high, spec(o.spec.usl)});
    t.rows.push_back({std::string("Percentile 50"), median, spec(o.spec.target)});
    t.rows.push_back({"Percentile " + fmt_num(100.0 * tail, 6), low, spec(o.spec.lsl)});
    const auto add = [&](const char* name, const char* key, double v) {
        if (!std::isfinite(v)) return;
        t.rows.push_back({std::string(name), v, std::monostate{}});
        out.scalars[key] = v;
    };
    const double upper = o.spec.usl ? (*o.spec.usl - median) / (high - median) : kNaN;
    const double lower = o.spec.lsl ? (median - *o.spec.lsl) / (median - low) : kNaN;
    if (o.spec.lsl && o.spec.usl) add("Pp(q)", "pp_q", (*o.spec.usl - *o.spec.lsl) / (high - low));
    add("Ppk(q)", "ppk_q", min_defined(upper, lower));
    add("Ppk (upper)(q)", "ppu_q", upper);
    add("Ppk (lower)(q)", "ppl_q", lower);
    if (o.spec.lsl && o.spec.usl) {
        const double target = o.spec.target.value_or(0.5 * (*o.spec.lsl + *o.spec.usl));
        const double side = median > target ? *o.spec.usl - target : target - *o.spec.lsl;
        if (side > 0.0) add("K(q)", "k_q", (median - target) / side);
    }
    t.footnotes.push_back("Based on the distance between equivalent " + fmt_num(o.k) + "-sigma limits; long-term performance.");
    return t;
}

Result<ProcedureOutput> build_capability_output(const CapabilityStudy& study, const CapabilityOptions& o, const JobContext& job) {
    const auto& all_x = study.original;
    const auto& map = study.transformation;
    const SpecLimits& raw = o.spec;
    SpecLimits spec;
    if (raw.lsl) spec.lsl = map.apply(*raw.lsl);
    if (raw.usl) spec.usl = map.apply(*raw.usl);
    if (raw.target) spec.target = map.apply(*raw.target);
    auto est = estimate_capability(study.sample, spec, o);
    if (!est) return est.error();
    const auto& e = *est;
    const auto ss = st::math::compute_summary_stats(all_x);
    const double sw = study.sample.sigma_within;
    const double so = o.normal() ? e.params[1] : kNaN;
    if (o.normal() && !std::isfinite(sw)) {
        return st::core::make_error(ErrorCode::InvalidArgument, "The data values are too large to compute a standard deviation.");
    }
    const bool has_within = o.normal() && sw > 0.0;
    const double mu = o.normal() ? e.params[0] : ss.mean;
    const double half = 0.5 * o.k;
    const double cp = e.index[kCp], cpk = e.index[kCpk], pp = e.index[kPp], ppk = e.index[kPpk], cpm = e.index[kCpm];
    const double within_mean = o.fixed() && o.normal() ? e.params[0] : study.sample.short_mean;
    const double cpu = has_within && spec.usl ? (*spec.usl - within_mean) / (half * sw) : kNaN;
    const double cpl = has_within && spec.lsl ? (within_mean - *spec.lsl) / (half * sw) : kNaN;

    size_t obs_below = 0, obs_above = 0;
    for (double v : all_x) {
        if (raw.lsl && v < *raw.lsl) ++obs_below;
        if (raw.usl && v > *raw.usl) ++obs_above;
    }
    const double count = static_cast<double>(all_x.size());
    const double obs_pct = 100.0 * static_cast<double>(obs_below + obs_above) / count;
    const double dpmo = e.index[kDpm];
    const auto z_bench = z_from_tail(dpmo * 1e-6);

    std::vector<std::pair<std::string, CellValue>> kv = {
        {"Sample Size (n)", static_cast<int64_t>(all_x.size())},
        {"Subgroups", static_cast<int64_t>(study.subgroups)}
    };
    if (map.active) {
        kv.push_back({"Transformation", map.describe()});
    }
    if (o.fixed()) kv.push_back({"Distribution Parameters", std::string("fixed by the user")});
    if (!o.normal()) {
        kv.push_back({"Distribution", o.distribution});
        kv.push_back({"Fitted Parameters", e.fit.describe()});
        if (map.threshold != 0.0 && !map.active) kv.push_back({"Lower Threshold", map.threshold});
        if (o.estimate_threshold) kv.push_back({"Lower Threshold (estimated)", e.fit.threshold});
        kv.push_back({"Mean of the Data", ss.mean});
        kv.push_back({"Median (fitted)", map.inverse(e.centre)});
        kv.push_back({"Equivalent " + fmt_num(o.k) + " Sigma Limits: Lower", map.inverse(e.low)});
        kv.push_back({"Equivalent " + fmt_num(o.k) + " Sigma Limits: Upper", map.inverse(e.high)});
    } else {
        kv.push_back({"Mean", mu});
        kv.push_back({"Sigma (Within)", sw});
        kv.push_back({"Sigma (Overall)", so});
    }
    const auto push = [&](const std::string& name, double v) { if (std::isfinite(v)) kv.push_back({name, v}); };
    if (raw.lsl) kv.push_back({"LSL", *raw.lsl});
    if (raw.usl) kv.push_back({"USL", *raw.usl});
    if (raw.target) kv.push_back({"Target", *raw.target});
    push("Cp", cp);
    push("Cpk", cpk);
    push("CPU", cpu);
    push("CPL", cpl);
    push("Pp", pp);
    push("Ppk", ppk);
    push("Cpm (Taguchi)", cpm);
    if (z_bench) {
        kv.push_back({"Z-Bench (overall)", *z_bench});
        kv.push_back({o.shift > 0.0 ? "Sigma Level (Z + 1.5)" : "Sigma Level (Z)", *z_bench + o.shift});
    }
    kv.push_back({"Expected % Out of Spec", dpmo * 1e-4});
    kv.push_back({"Expected DPMO / PPM", dpmo});
    kv.push_back({"Observed % Out of Spec", obs_pct});
    if (!o.normal()) {
        const auto gof = goodness_of_fit(e.fit, study.sample.x);
        kv.push_back({"Kolmogorov-Smirnov D", gof.ks});
        kv.push_back({o.fixed() ? "KS p-value" : "KS p-value (approximate)", finite_cell(kolmogorov_p_value(gof.ks, all_x.size()))});
    } else if (all_x.size() >= 8) {
        const auto ad = st::math::anderson_darling_normal(study.sample.x);
        kv.push_back({"Anderson-Darling A^2*", ad.a2_star});
        kv.push_back({"AD Normality p-value", ad.p_value});
    }

    ProcedureOutput out;
    out.procedure_id = study.id;
    out.title = study.title;
    const auto scalar = [&](const char* name, double v) { if (std::isfinite(v)) out.scalars[name] = v; };
    scalar("cp", cp);
    scalar("cpk", cpk);
    scalar("pp", pp);
    scalar("ppk", ppk);
    scalar("cpm", cpm);
    scalar("cpc", e.index[kCpc]);
    if (z_bench) out.scalars["z_bench"] = *z_bench;
    out.scalars["dpmo"] = dpmo;
    out.scalars["pct_oos_obs"] = obs_pct;
    if (o.normal()) {
        out.scalars["sigma_within"] = sw;
        out.scalars["sigma_overall"] = so;
    }
    if (map.active) out.scalars["power"] = map.power;
    if (o.estimate_threshold) out.scalars["threshold"] = e.fit.threshold;
    const double judged = has_within ? cpk : ppk;
    out.alert_status = (judged < 1.0) ? "alert" : (judged < 1.33 ? "warning" : "ok");
    if (o.normal() && !has_within) {
        out.warnings.push_back("There is no short-term variation, so Cp and Cpk cannot be computed.");
    }
    if (o.normal()) {
        out.analysis_summary = study.title + ": mean=" + fmt_num(mu) + ", sigma_within=" + fmt_num(sw) + ", sigma_overall=" + fmt_num(so);
    } else {
        out.analysis_summary = study.title + ": " + o.distribution + " distribution (" + e.fit.describe() + ")";
    }
    out.analysis_summary += (std::isfinite(cp) ? (", Cp=" + fmt_num(cp)) : "") + (std::isfinite(cpk) ? (", Cpk=" + fmt_num(cpk)) : "") +
                            (std::isfinite(ppk) ? (", Ppk=" + fmt_num(ppk)) : "") + ", DPMO=" + fmt_num(dpmo, 6) + ".";
    out.tables.push_back(make_kv_table("summary", "Capability Indices", kv, out.analysis_summary));

    // Specifications
    TableOutput st_table;
    st_table.key = "specifications";
    st_table.title = "Specifications";
    st_table.headers = {"Specification", "Value", "Observed Beyond Spec (%)", "Z-Score", "Estimated Beyond Spec (%)", "DPM"};
    if (raw.usl) st_table.rows.push_back({"USL", *raw.usl, 100.0 * static_cast<double>(obs_above) / count, finite_cell(e.z_upper), 100.0 * e.p_above, 1e6 * e.p_above});
    if (raw.target) {
        st_table.rows.push_back({"Nominal", *raw.target, std::monostate{}, o.normal() ? CellValue{(*spec.target - mu) / so} : CellValue{std::monostate{}},
                                 std::monostate{}, std::monostate{}});
    }
    if (raw.lsl) st_table.rows.push_back({"LSL", *raw.lsl, 100.0 * static_cast<double>(obs_below) / count, finite_cell(-e.z_lower), 100.0 * e.p_below, 1e6 * e.p_below});
    st_table.rows.push_back({"Total", std::monostate{}, obs_pct, std::monostate{}, dpmo * 1e-4, dpmo});
    if (!o.normal()) st_table.footnotes.push_back("Z-scores are those of a normal distribution with the same percentage beyond the limit.");
    out.tables.push_back(std::move(st_table));

    // Short-term and long-term indices side by side
    TableOutput it;
    it.key = "indices";
    it.title = "Short-Term and Long-Term Indices";
    it.headers = {"Index", "Short-Term Capability", "Long-Term Performance"};
    const auto row = [&](const std::string& name, double s, double l) {
        if (std::isfinite(s) || std::isfinite(l)) it.rows.push_back({name, finite_cell(s), finite_cell(l)});
    };
    const double ratio = o.k / 8.0;
    const double short_mean = within_mean;
    const double zsu = has_within && spec.usl ? (*spec.usl - short_mean) / sw : kNaN;
    const double zsl = has_within && spec.lsl ? (short_mean - *spec.lsl) / sw : kNaN;
    const double p_short = has_within ? (spec.usl ? st::math::normal_cdf(-zsu) : 0.0) + (spec.lsl ? st::math::normal_cdf(-zsl) : 0.0) : kNaN;
    row("Sigma", o.normal() ? sw : kNaN, so);
    row("Cp/Pp", cp, pp);
    row("CR/PR (%)", 100.0 / cp, 100.0 / pp);
    row("CM/PM", cp * ratio, pp * ratio);
    row("Zusl", zsu, e.z_upper);
    row("Zlsl", zsl, e.z_lower);
    row("Zmin", min_defined(zsu, zsl), min_defined(e.z_upper, e.z_lower));
    row("Cpk/Ppk", cpk, ppk);
    if (spec.lsl && spec.usl && (o.normal() || !o.percentiles)) {
        row("Cpk/Ppk (upper)", cpu, e.z_upper / half);
        row("Cpk/Ppk (lower)", cpl, e.z_lower / half);
    }
    row("CCpk", e.index[kCCpk], kNaN);
    row("Cpm", kNaN, cpm);
    row("Cpc", kNaN, e.index[kCpc]);
    if (spec.lsl && spec.usl) {
        const double t = spec.target.value_or(0.5 * (*spec.lsl + *spec.usl));
        const double side = e.centre > t ? *spec.usl - t : t - *spec.lsl;
        if (side > 0.0) row("K", kNaN, (e.centre - t) / side);
    }
    row("% beyond spec", 100.0 * p_short, dpmo * 1e-4);
    row("DPM", 1e6 * p_short, dpmo);
    row("Sigma Quality Level", score(p_short) + o.shift, score(dpmo * 1e-6) + o.shift);
    it.footnotes.push_back("Based on " + fmt_num(o.k) + " sigma limits." + (o.shift > 0.0 ? " The Sigma Quality Level includes a 1.5 sigma drift in the mean." : ""));
    if (o.normal()) it.footnotes.push_back("Short-term sigma estimated by: " + o.short_term + ".");
    else it.footnotes.push_back(o.percentiles ? "Indices use the distances between percentiles of the fitted distribution."
                                              : "Indices use the normal Z-scores that correspond to the fitted percentages beyond the limits.");
    if (map.active) it.footnotes.push_back("Indices refer to the transformed data and limits.");
    out.tables.push_back(std::move(it));

    // Confidence limits
    if (o.limits != "None") {
        TableOutput ct;
        ct.key = "intervals";
        const bool two = o.limits == "TwoSided";
        ct.title = fmt_num(o.confidence, 6) + (two ? "% Confidence Intervals" : "% Lower Confidence Bounds") + (o.bootstrap ? " (Bootstrap)" : "");
        ct.headers = {"Index", "Estimate", "Lower Limit", "Upper Limit"};
        IndexLimits lim;
        bool available = true;
        if (o.bootstrap) {
            auto b = bootstrap_limits(study.resample, spec, o, job);
            if (!b) return b.error();
            lim = *b;
            ct.footnotes.push_back(std::to_string(o.samples) + " bootstrap samples, percentile method, seed " + std::to_string(o.seed) + ". " +
                                   study.resampling_note);
            if (!o.normal() && !o.fixed()) ct.footnotes.push_back("The " + o.distribution + " distribution was fitted again to every sample.");
            if (map.active) ct.footnotes.push_back("The transformation was kept fixed, so the uncertainty of an optimized power is not included.");
            if (lim.failed > 0) {
                ct.footnotes.push_back("The distribution could not be fitted to " + std::to_string(lim.failed) + " of the samples.");
            }
        } else if (o.normal()) {
            lim = formula_limits(study.sample, e, spec, o);
        } else {
            available = false;
            ct.summary_text = "Not available: the formulas assume normal data. Choose the bootstrap method.";
        }
        bool reversed = false;
        if (available && o.fixed()) {
            ct.footnotes.push_back("The distribution parameters are fixed, so indices that depend on them alone have no confidence limits.");
        }
        for (size_t i = 0; available && i < kIndexCount; ++i) {
            if (!std::isfinite(e.index[i])) continue;
            if (o.fixed() && i != kCp && i != kCpk && i != kCpc) continue;
            const bool dpm = i == kDpm;  // smaller is better
            if (std::isnan(lim.lower[i]) && std::isnan(lim.upper[i])) {
                if (o.bootstrap) ct.rows.push_back({kIndexNames[i], e.index[i], std::monostate{}, std::monostate{}});
                continue;
            }
            const bool show_lower = two || !dpm, show_upper = two || dpm;
            reversed = reversed || (dpm && !two);
            ct.rows.push_back({kIndexNames[i], e.index[i], show_lower ? finite_cell(lim.lower[i]) : CellValue{std::monostate{}},
                               show_upper ? finite_cell(lim.upper[i]) : CellValue{std::monostate{}}});
            std::string key = kIndexNames[i];
            std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (show_lower) scalar((key + "_lower").c_str(), lim.lower[i]);
            if (show_upper) scalar((key + "_upper").c_str(), lim.upper[i]);
        }
        if (reversed) ct.footnotes.push_back("For DPM the bound on quality is an upper limit.");
        out.tables.push_back(std::move(ct));
    }

    // Histogram, fitted densities and specification limits, always in the original units
    const auto hist = st::math::compute_histogram(all_x, 0);
    PlotSpec plot;
    plot.key = "plot";
    plot.title = study.title;
    plot.kind = PlotKind::Histogram;
    plot.x_label = "Value";
    plot.y_label = "Density";
    PlotSeries bars;
    bars.name = "Histogram";
    bars.kind = PlotKind::Bar;
    bars.color = "#93C5FD";
    for (size_t i = 0; i < hist.midpoints.size(); ++i) {
        bars.x.push_back(hist.midpoints[i]);
        bars.y.push_back(hist.bin_width > 0.0 ? hist.rel_freq[i] / hist.bin_width : 0.0);
    }
    plot.series.push_back(std::move(bars));

    const double margin = 0.5 * ss.stddev;
    double lo_x = std::min(ss.minimum, raw.lsl.value_or(ss.minimum)) - margin;
    const double hi_x = std::max(ss.maximum, raw.usl.value_or(ss.maximum)) + margin;
    if (map.active) lo_x = std::max(lo_x, map.threshold + 1e-3 * (ss.minimum - map.threshold));
    constexpr int kGrid = 80;
    PlotSeries overall, within;
    overall.name = o.normal() ? "Overall Normal" : "Fitted " + o.distribution;
    overall.color = "#1D4ED8";
    within.name = "Within Normal";
    within.color = "#DC2626";
    within.line_style = "dash";
    for (auto* s : {&overall, &within}) {
        s->kind = PlotKind::Line;
        s->show_line = true;
        s->show_markers = false;
    }
    for (int i = 0; i < kGrid; ++i) {
        const double xv = lo_x + (hi_x - lo_x) * static_cast<double>(i) / static_cast<double>(kGrid - 1);
        const double y = map.apply(xv), slope = map.slope(xv);
        const double density = e.fit.pdf(y) * slope;
        if (std::isfinite(density)) {
            overall.x.push_back(xv);
            overall.y.push_back(density);
        }
        if (has_within) {
            within.x.push_back(xv);
            within.y.push_back(st::math::normal_pdf(y, within_mean, sw) * slope);
        }
    }
    plot.series.push_back(std::move(overall));
    if (has_within) plot.series.push_back(std::move(within));
    if (raw.lsl) plot.ref_lines.push_back({false, *raw.lsl, "LSL = " + fmt_num(*raw.lsl), "#DC2626", "dash"});
    if (raw.usl) plot.ref_lines.push_back({false, *raw.usl, "USL = " + fmt_num(*raw.usl), "#DC2626", "dash"});
    if (raw.target) plot.ref_lines.push_back({false, *raw.target, "Target = " + fmt_num(*raw.target), "#16A34A", "dot"});
    out.plots.push_back(std::move(plot));

    out.plots.push_back(probability_plot(study, e, o));
    out.plots.push_back(tolerance_chart(study, raw));
    out.tables.push_back(tolerance_table(study, o));
    out.tables.push_back(goodness_of_fit_table(study, e, o));
    if (o.compare) out.tables.push_back(comparison_table(study, o, job));
    if (o.pearson) {
        auto t = pearson_table(study, o, out);
        out.tables.push_back(std::move(t));
    }
    return out;
}

const std::vector<OutputPaneSpec> kCapabilityPanes = {
    {"summary", "Capability Indices", OutputKind::Table, true, {}},
    {"specifications", "Specifications", OutputKind::Table, true, {}},
    {"indices", "Short-Term and Long-Term Indices", OutputKind::Table, true, {}},
    {"intervals", "Confidence Limits", OutputKind::Table, true, {}},
    {"plot", "Capability Histogram", OutputKind::Plot, true, {}},
    {"probability_plot", "Probability Plot", OutputKind::Plot, true, {}},
    {"tolerance_chart", "Tolerance Chart", OutputKind::Plot, true, {}},
    {"tolerance", "Tolerance Limits", OutputKind::Table, true, {}},
    {"goodness_of_fit", "Goodness-of-Fit Tests", OutputKind::Table, true, {}},
    {"x_chart", "X or X-Bar Chart", OutputKind::Plot, true, {}},
    {"range_chart", "MR(2) or R Chart", OutputKind::Plot, true, {}},
    {"x_signals", "X or X-Bar Chart Signals", OutputKind::Table, true, {}},
    {"range_signals", "MR(2) or R Chart Signals", OutputKind::Table, true, {}},
    {"comparison", "Comparison of Alternative Distributions", OutputKind::Table, true, {}},
    {"pearson", "Pearson Curve Capability Indices", OutputKind::Table, true, {}}
};

// E[sqrt(Q)] for Q = sum of squared successive differences of n standard normal values over
// 2 (n - 1): the bias correction c4'(n) of the mean SSD estimate of sigma. Q is a weighted sum of
// chi-squares with weights (1 - cos(pi i / n)) / (n - 1), whose Laplace transform L gives
// E[sqrt(Q)] = integral over s of (1 - L(s)) s^(-3/2) / (2 sqrt(pi)).
double ssd_bias(size_t n) {
    const double m = static_cast<double>(n) - 1.0;
    if (n > 1000) return 1.0 - (3.0 * m - 1.0) / (8.0 * m * m);  // 1 - Var(Q) / 8
    constexpr double h = 0.05;
    double sum = 0.0;
    for (int j = -1600; j <= 1600; ++j) {  // s = exp(u)
        const double u = j * h, s = std::exp(u);
        double log_l = 0.0;
        for (size_t i = 1; i < n; ++i) {
            log_l -= 0.5 * std::log1p(2.0 * s * (1.0 - std::cos(std::numbers::pi * static_cast<double>(i) / static_cast<double>(n))) / m);
        }
        sum += -std::expm1(log_l) * std::exp(-0.5 * u) * h;
    }
    return sum / (2.0 * std::sqrt(std::numbers::pi));
}

// =============================================================================
// 1. CAPABILITY1 — Process Capability Analysis (Individuals)
// =============================================================================
class Capability1Proc final : public IProcedure {
    static OptionSpec short_term() {
        return {"ShortTermSigma", "Short-Term Sigma", OptionKind::Enum, "AverageMR", 0.0, 0.0, false, {"AverageMR", "MedianMR", "MeanSSD"},
                "From the average or median moving range, or from the squared successive differences."};
    }

public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPABILITY1", "Capability Analysis (Individuals)",
            "SPC/Capability Analysis/Variables (Individuals)", "SPC",
            "Process capability analysis (Cp, Cpk, Pp, Ppk, Cpm, Z-bench, DPMO) for individual measurements, normal or not, with confidence limits.",
            "Capability Analysis (Variable Data).md",
            {"spc", "capability", "cp", "cpk", "ppk", "cpm", "dpmo", "bootstrap"},
            {"CAPABILITY"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Measurements", InputKind::NumericColumn, true, "Column of process measurements.", ""}};
    }

    std::vector<OptionSpec> options() const override { return capability_option_specs(short_term(), "None"); }
    std::vector<OutputPaneSpec> outputs() const override { return kCapabilityPanes; }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        const auto series = extract_series(**col_res, req);
        if (series.values.size() < 3) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 3 observations.");
        OptionReader opt(req);
        const auto o = read_capability_options(req, opt, short_term(), "None");
        if (opt.failed()) return opt.error();
        auto map = capability_transformation(series.values, o);
        if (!map) return map.error();

        CapabilityStudy study;
        study.id = "CAPABILITY1";
        study.title = "Capability Analysis (Individuals)";
        study.original = series.values;
        study.transformation = *map;
        study.subgroups = static_cast<int>(series.values.size());
        auto& x = study.sample.x;
        for (double v : series.values) x.push_back(map->apply(v));
        const auto moving = series.moving_ranges_of(x);
        const auto& ranges = moving.ranges;

        const double ssd = o.short_term == "MeanSSD" && o.bias != "None" ? ssd_bias(ranges.size() + 1) : 1.0;
        const auto sigma_within = [method = o.short_term, ssd](std::vector<double>& r) {
            if (r.empty()) return 0.0;
            const double m = static_cast<double>(r.size());
            if (method == "MedianMR") {
                // The median of |x1 - x2| is sqrt(2) times the upper quartile of the normal distribution.
                std::sort(r.begin(), r.end());
                const double median = 0.5 * (r[(r.size() - 1) / 2] + r[r.size() / 2]);
                return median / (std::sqrt(2.0) * st::math::normal_quantile(0.75));
            }
            double sum = 0.0;
            if (method == "MeanSSD") {
                for (double v : r) sum += v * v;
                return std::sqrt(0.5 * sum / m) / ssd;
            }
            for (double v : r) sum += v;
            return sum / m / const_d2(2);
        };
        double mean = 0.0;
        for (double v : x) mean += v / static_cast<double>(x.size());
        study.sample.short_mean = mean;
        auto copy = ranges;
        study.sample.sigma_within = sigma_within(copy);

        // Long-term indices: observations drawn with replacement. Short-term indices need the
        // order of the data, so blocks of adjacent observations with their moving ranges are drawn.
        study.resampling_note = "Observations are drawn with replacement; short-term indices use blocks of adjacent observations, "
                                "because moving ranges depend on their order.";
        study.resample = [&x, &moving, sigma_within, normal = o.normal()](std::mt19937_64& rng, CapabilitySample& s) {
            const size_t n = x.size(), m = moving.ranges.size();
            s.x.resize(n);
            for (double& v : s.x) v = x[rng() % n];
            if (!normal || m == 0) return;
            const auto block = static_cast<size_t>(std::ceil(std::cbrt(static_cast<double>(m))));
            std::vector<double> r;
            double total = 0.0;
            while (r.size() < m) {
                const size_t start = rng() % m;
                for (size_t j = 0; j < block && r.size() < m; ++j) {
                    const size_t i = (start + j) % m;
                    r.push_back(moving.ranges[i]);
                    total += x[moving.ends[i]];
                }
            }
            s.short_mean = total / static_cast<double>(m);
            s.sigma_within = sigma_within(r);
        };
        auto out = build_capability_output(study, o, job);
        if (out) add_control_charts(db, req, job, false, o.chart_runs, *out);
        if (out && o.bootstrap && o.limits != "None" && x.size() < 50) {
            out->warnings.push_back("Bootstrap limits from only " + std::to_string(x.size()) +
                                    " observations tend to be too narrow; about 50 or more are advisable.");
        }
        return out;
    }
};

// =============================================================================
// 2. CAPABILITY2 — Process Capability Analysis (Subgrouped / Multiple Data)
// =============================================================================
class Capability2Proc final : public IProcedure {
    static OptionSpec short_term() {
        return {"WithinMethod", "Within-Sigma Method", OptionKind::Enum, "Rbar", 0.0, 0.0, false, {"Rbar", "Sbar", "PooledSD"},
                "Method for within-subgroup sigma."};
    }

public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPABILITY2", "Capability Analysis (Subgrouped)",
            "SPC/Capability Analysis/Variables (Subgrouped)", "SPC",
            "Within-subgroup and overall process capability analysis (Cp, Cpk, Pp, Ppk, Cpm, DPMO), normal or not, with confidence limits.",
            "Capability Analysis (Variable Data).md",
            {"spc", "capability", "subgrouped", "cp", "cpk", "ppk", "bootstrap"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Column(s)", InputKind::NumericColumnList, true, "Single column or wide subgroup columns.", ""},
            {"Subgroup", "Subgroup ID Column", InputKind::AnyColumn, false, "Optional subgroup ID column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        auto list = capability_option_specs(short_term(), "ShortTerm");
        list.insert(list.begin(), {"SubgroupSize", "Subgroup Size", OptionKind::Int, 5, 2.0, 200.0, true, {}, "Fixed subgroup size."});
        return list;
    }
    std::vector<OutputPaneSpec> outputs() const override { return kCapabilityPanes; }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5);
        if (!sg_res) return sg_res.error();
        OptionReader opt(req);
        const auto o = read_capability_options(req, opt, short_term(), "ShortTerm");
        if (opt.failed()) return opt.error();

        CapabilityStudy study;
        study.id = "CAPABILITY2";
        study.title = "Capability Analysis (Subgrouped)";
        for (const auto& sg : sg_res->groups) study.original.insert(study.original.end(), sg.values.begin(), sg.values.end());
        auto map = capability_transformation(study.original, o);
        if (!map) return map.error();
        study.transformation = *map;
        study.subgroups = static_cast<int>(sg_res->groups.size());

        // Per subgroup: values and its share of the weighted average of sigma estimates.
        struct Group { std::vector<double> x; double weight; double estimate; };
        const bool pooled = o.short_term == "PooledSD", correct = o.bias != "None";
        std::vector<Group> groups;
        for (const auto& sg : sg_res->groups) {
            Group g{{}, 0.0, 0.0};
            for (double v : sg.values) g.x.push_back(map->apply(v));
            const auto s = st::math::compute_summary_stats(g.x);
            const int n = static_cast<int>(g.x.size());
            const double c4 = const_c4(n);
            if (o.short_term == "Rbar") {
                g.weight = std::pow(const_d2(n) / const_d3(n), 2);
                g.estimate = s.range / const_d2(n);
            } else if (pooled) {
                g.weight = n - 1.0;
                g.estimate = s.variance;
            } else {
                g.weight = correct ? c4 * c4 / (1.0 - c4 * c4) : n;
                g.estimate = correct ? s.stddev / c4 : s.stddev;
            }
            groups.push_back(std::move(g));
        }
        const auto combine = [&groups, pooled, correct](const std::vector<size_t>& chosen, CapabilitySample& s) {
            s.x.clear();
            double num = 0.0, den = 0.0, total = 0.0;
            for (size_t i : chosen) {
                const Group& g = groups[i];
                num += g.weight * g.estimate;
                den += g.weight;
                s.x.insert(s.x.end(), g.x.begin(), g.x.end());
            }
            for (double v : s.x) total += v;
            s.short_mean = total / static_cast<double>(s.x.size());
            s.sigma_within = num / den;
            if (pooled) s.sigma_within = std::sqrt(num / den) / (correct ? const_c4(static_cast<int>(den + 1.0)) : 1.0);
        };
        std::vector<size_t> every(groups.size());
        std::iota(every.begin(), every.end(), size_t{0});
        combine(every, study.sample);
        study.resampling_note = "Whole subgroups are drawn with replacement, which keeps the variation within and between them.";
        study.resample = [&groups, combine, chosen = every](std::mt19937_64& rng, CapabilitySample& s) mutable {
            for (size_t& c : chosen) c = rng() % groups.size();
            combine(chosen, s);
        };
        auto out = build_capability_output(study, o, job);
        if (!out) return out.error();
        add_control_charts(db, req, job, true, o.chart_runs, *out);
        out->warnings.insert(out->warnings.end(), sg_res->notes.begin(), sg_res->notes.end());
        if (o.bootstrap && o.limits != "None" && groups.size() < 20) {
            out->warnings.push_back("Bootstrap limits from only " + std::to_string(groups.size()) +
                                    " subgroups tend to be too narrow; about 20 or more are advisable.");
        }
        return out;
    }
};

// =============================================================================
// 3. CAPABILITYMVNEW — Multivariate Capability Analysis (MCpk from the joint yield)
// =============================================================================
struct BoxProbability {
    double outside{0.0};         // probability of falling outside the box
    double standard_error{0.0};  // of `outside`
};

// Probability that a multivariate normal vector with this correlation matrix falls outside
// the box [lo, hi] (standardized limits, infinite where there is none). Genz's sequential
// conditioning on a randomly shifted Richtmyer lattice; the seed is fixed, so a given
// analysis always reports the same number.
Result<BoxProbability> mvn_outside_box(const Eigen::MatrixXd& corr, const std::vector<double>& lo,
                                       const std::vector<double>& hi, const JobContext& job, int points = 8192) {
    const Eigen::Index p = corr.rows();
    const Eigen::LLT<Eigen::MatrixXd> llt(corr);
    if (llt.info() != Eigen::Success) {
        return st::core::make_error(ErrorCode::SingularMatrix, "Correlation matrix is singular.");
    }
    const Eigen::MatrixXd L = llt.matrixL();
    std::vector<double> generator;
    for (int candidate = 2; static_cast<Eigen::Index>(generator.size()) < p; ++candidate) {
        bool prime = true;
        for (int q = 2; q * q <= candidate; ++q) prime = prime && candidate % q != 0;
        if (prime) generator.push_back(std::sqrt(static_cast<double>(candidate)));
    }
    constexpr int kShifts = 12;
    std::mt19937_64 rng(20240601);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<double> y(static_cast<size_t>(p)), shift(static_cast<size_t>(p));
    double sum = 0.0, sum_sq = 0.0;
    for (int s = 0; s < kShifts; ++s) {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        for (double& v : shift) v = unit(rng);
        double total = 0.0;
        for (int i = 1; i <= points; ++i) {
            double inside = 1.0, outside = 0.0;
            for (Eigen::Index j = 0; j < p; ++j) {
                const size_t sj = static_cast<size_t>(j);
                double center = 0.0;
                for (Eigen::Index l = 0; l < j; ++l) center += L(j, l) * y[static_cast<size_t>(l)];
                const double below = st::math::normal_cdf((lo[sj] - center) / L(j, j));
                const double above = st::math::normal_cdf((center - hi[sj]) / L(j, j));
                // Accumulate the outside probability itself, so that a tiny one keeps its digits.
                outside += inside * std::min(1.0, below + above);
                const double width = std::max(0.0, 1.0 - below - above);
                inside *= width;
                double u = i * generator[sj] + shift[sj];
                u = std::abs(2.0 * (u - std::floor(u)) - 1.0);  // tent transform
                y[sj] = st::math::normal_quantile(std::clamp(below + u * width, 1e-300, 1.0 - 1e-16));
            }
            total += outside;
        }
        const double mean = total / points;
        sum += mean;
        sum_sq += mean * mean;
    }
    BoxProbability r;
    r.outside = sum / kShifts;
    r.standard_error = std::sqrt(std::max(0.0, sum_sq / kShifts - r.outside * r.outside) / (kShifts - 1));
    return r;
}

// "3, , 7.5" -> {3, none, 7.5}. A wholly blank text means no limits at all.
std::vector<std::optional<double>> parse_limit_list(const std::string& key, const std::string& text, size_t p,
                                                    OptionReader& opt) {
    std::vector<std::optional<double>> out;
    if (text.find_first_not_of(" \t,;") == std::string::npos) return std::vector<std::optional<double>>(p);
    size_t pos = 0;
    while (true) {
        const size_t end = std::min(text.find_first_of(",;", pos), text.size());
        const std::string item = text.substr(pos, end - pos);
        if (item.find_first_not_of(" \t") == std::string::npos) {
            out.push_back(std::nullopt);
        } else {
            out.push_back(parse_finite_number(item));
            if (!out.back()) opt.fail(key + ": '" + item + "' is not a number.");
        }
        if (end == text.size()) break;
        pos = end + 1;
    }
    if (out.size() != p) {
        opt.fail(key + " has " + std::to_string(out.size()) + " entries for " + std::to_string(p) +
                 " variables; leave an entry blank when a variable has no such limit.");
        out.resize(p);
    }
    return out;
}

// Krishnamoorthy and Mathew (2009), Algorithm 9.2: simulate the eigenvalues of the sample
// covariance and the distance of the sample mean; approximate the content quantile of each
// resulting ellipsoid from its first three cumulants; take the confidence quantile.
Result<double> ellipsoid_tolerance_factor(Eigen::Index n, Eigen::Index p, double coverage, double confidence,
                                       const JobContext& job) {
    constexpr size_t kReps = 100000;
    const double df = static_cast<double>(n - 1);
    std::mt19937_64 rng(20240601);  // fixed seed: the same data always give the same factor
    std::normal_distribution<double> normal;
    std::vector<std::chi_squared_distribution<double>> chi;
    for (Eigen::Index i = 0; i < p; ++i) chi.emplace_back(df - static_cast<double>(i));
    std::vector<double> c(kReps);
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(p, p);
    Eigen::MatrixXd W(p, p);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(p);
    for (size_t r = 0; r < kReps; ++r) {
        if (r % 1000 == 0 && job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        for (Eigen::Index i = 0; i < p; ++i) {
            A(i, i) = std::sqrt(chi[static_cast<size_t>(i)](rng));
            for (Eigen::Index j = 0; j < i; ++j) A(i, j) = normal(rng);
        }
        W.noalias() = A * A.transpose();
        es.compute(W, Eigen::EigenvaluesOnly);
        double c1 = 0.0, c2 = 0.0, c3 = 0.0;
        for (Eigen::Index i = 0; i < p; ++i) {
            const double l = es.eigenvalues()(i) / df;
            const double g = normal(rng);
            const double q = g * g / static_cast<double>(n);
            c1 += (1.0 + q) / l;
            c2 += (1.0 + 2.0 * q) / (l * l);
            c3 += (1.0 + 3.0 * q) / (l * l * l);
        }
        const double a = c2 * c2 * c2 / (c3 * c3);
        c[r] = c1 + std::sqrt(c2 / a) * (st::math::chi2_quantile(coverage, a) - a);
    }
    const auto pos = c.begin() + static_cast<std::ptrdiff_t>(
        std::min(kReps - 1, static_cast<size_t>(confidence * static_cast<double>(kReps))));
    std::nth_element(c.begin(), pos, c.end());
    return *pos;
}

// Results of one multivariate study that its additional tables and plots share.
struct MvStudy {
    const Eigen::MatrixXd& X;
    const std::vector<std::string>& names;
    std::vector<size_t> rows;  // source rows, 1-based
    std::vector<std::optional<double>> lsl, usl;
    Eigen::RowVectorXd mean;
    Eigen::MatrixXd S, S_inv, corr;
    size_t first{0}, second{1};  // plotted variables
};

PlotSeries line_series(const std::string& name, const std::string& color, const std::string& style = "solid") {
    PlotSeries s;
    s.name = name;
    s.kind = PlotKind::Line;
    s.color = color;
    s.line_style = style;
    s.show_line = true;
    s.show_markers = false;
    return s;
}

// Points of (x - mean)' S^-1 (x - mean) = radius^2 for the two plotted variables.
PlotSeries ellipse_series(const MvStudy& d, double radius, const std::string& name, const std::string& color) {
    auto s = line_series(name, color);
    const auto a = static_cast<Eigen::Index>(d.first), b = static_cast<Eigen::Index>(d.second);
    const double sa = std::sqrt(d.S(a, a)), sb = std::sqrt(d.S(b, b)), r = d.corr(a, b);
    for (int i = 0; i <= 120; ++i) {
        const double t = 2.0 * std::numbers::pi * i / 120.0;
        s.x.push_back(d.mean(a) + radius * sa * std::cos(t));
        s.y.push_back(d.mean(b) + radius * sb * (r * std::cos(t) + std::sqrt(1.0 - r * r) * std::sin(t)));
    }
    return s;
}

// Rectangle between limits; a missing limit is drawn at the edge of the plotted range.
PlotSeries rectangle_series(const PlotSpec& plot, std::optional<double> x0, std::optional<double> x1, std::optional<double> y0,
                            std::optional<double> y1, const std::string& name, const std::string& color, const std::string& style) {
    auto s = line_series(name, color, style);
    const double l = x0.value_or(plot.x_min), r = x1.value_or(plot.x_max), b = y0.value_or(plot.y_min), t = y1.value_or(plot.y_max);
    s.x = {l, r, r, l, l};
    s.y = {b, b, t, t, b};
    return s;
}

// Axis range that shows an ellipse of this radius, the data and the limits of both variables.
void set_bounds(PlotSpec& plot, const MvStudy& d, double radius, const std::vector<double>& more_x = {}, const std::vector<double>& more_y = {}) {
    const auto range = [&](size_t j, const std::vector<double>& more, double& lo, double& hi) {
        const auto ej = static_cast<Eigen::Index>(j);
        const double sd = std::sqrt(d.S(ej, ej));
        lo = std::min(d.mean(ej) - radius * sd, d.X.col(ej).minCoeff());
        hi = std::max(d.mean(ej) + radius * sd, d.X.col(ej).maxCoeff());
        auto all = more;
        for (const auto& v : {d.lsl[j], d.usl[j]}) if (v) all.push_back(*v);
        for (double v : all) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        const double pad = 0.05 * (hi - lo);
        lo -= pad;
        hi += pad;
    };
    range(d.first, more_x, plot.x_min, plot.x_max);
    range(d.second, more_y, plot.y_min, plot.y_max);
    plot.has_x_bounds = plot.has_y_bounds = true;
    plot.x_label = d.names[d.first];
    plot.y_label = d.names[d.second];
}

// Density of the fitted bivariate normal distribution, and the ellipse with the region within the limits.
void add_capability_plots(const MvStudy& d, double dpm, ProcedureOutput& out) {
    const auto a = static_cast<Eigen::Index>(d.first), b = static_cast<Eigen::Index>(d.second);
    const double sa = std::sqrt(d.S(a, a)), sb = std::sqrt(d.S(b, b)), r = d.corr(a, b);
    const double radius = std::sqrt(st::math::chi2_quantile(0.9973, 2.0));

    PlotSpec surface;
    surface.key = "capability_plot";
    surface.title = "Multivariate Capability Plot";
    surface.subtitle = "DPM = " + fmt_num(dpm, 6);
    surface.kind = PlotKind::Surface3D;
    surface.x_label = d.names[d.first];
    surface.y_label = d.names[d.second];
    surface.z_label = "Density";
    constexpr int kGrid = 41;
    const auto at = [&](Eigen::Index j, double sd, int i) { return d.mean(j) + sd * 3.5 * (2.0 * i / (kGrid - 1) - 1.0); };
    for (int i = 0; i < kGrid; ++i) {
        const double y = (at(b, sb, i) - d.mean(b)) / sb;
        std::vector<double> row;
        for (int j = 0; j < kGrid; ++j) {
            const double x = (at(a, sa, j) - d.mean(a)) / sa;
            const double q = (x * x - 2.0 * r * x * y + y * y) / (1.0 - r * r);
            row.push_back(std::exp(-0.5 * q) / (2.0 * std::numbers::pi * sa * sb * std::sqrt(1.0 - r * r)));
        }
        surface.matrix.push_back(std::move(row));
        surface.row_labels.push_back(fmt_num(at(b, sb, i)));
        surface.col_labels.push_back(fmt_num(at(a, sa, i)));
    }
    surface.has_x_bounds = surface.has_y_bounds = true;
    surface.x_min = at(a, sa, 0);
    surface.x_max = at(a, sa, kGrid - 1);
    surface.y_min = at(b, sb, 0);
    surface.y_max = at(b, sb, kGrid - 1);
    surface.region_x_lower = d.lsl[d.first];
    surface.region_x_upper = d.usl[d.first];
    surface.region_y_lower = d.lsl[d.second];
    surface.region_y_upper = d.usl[d.second];
    out.plots.push_back(std::move(surface));

    PlotSpec plot;
    plot.key = "ellipse";
    plot.title = "99.73% Capability Ellipse";
    if (out.scalars.contains("mcpk")) plot.subtitle = "MCpk = " + fmt_num(out.scalars.at("mcpk"));
    plot.kind = PlotKind::Line;
    set_bounds(plot, d, radius);
    plot.series.push_back(rectangle_series(plot, d.lsl[d.first], d.usl[d.first], d.lsl[d.second], d.usl[d.second],
                                           "Within specifications", "#DC2626", "solid"));
    plot.series.push_back(ellipse_series(d, radius, "99.73% ellipse", "#1D4ED8"));
    out.plots.push_back(std::move(plot));
}

TableOutput correlation_table(const MvStudy& d) {
    TableOutput t;
    t.key = "correlation";
    t.title = "Correlation Matrix";
    t.headers = {""};
    for (size_t i = 0; i < d.names.size(); ++i) {
        t.headers.push_back(d.names[i]);
        std::vector<CellValue> row = {d.names[i]};
        for (Eigen::Index j = 0; j < d.corr.cols(); ++j) row.push_back(d.corr(static_cast<Eigen::Index>(i), j));
        t.rows.push_back(std::move(row));
    }
    return t;
}

// Shapiro-Wilk per variable and Royston's H for all of them together.
TableOutput normality_table(const MvStudy& d, ProcedureOutput& out) {
    TableOutput t;
    t.key = "normality";
    t.title = "Tests for Normality";
    t.headers = {"Test", "Statistic", "P-Value"};
    const auto n = static_cast<double>(d.X.rows());
    const double p = static_cast<double>(d.names.size());
    double sum = 0.0;
    for (size_t j = 0; j < d.names.size(); ++j) {
        const Eigen::VectorXd c = d.X.col(static_cast<Eigen::Index>(j));
        const auto w = st::math::shapiro_wilk_test({c.data(), c.data() + c.size()});
        t.rows.push_back({"Shapiro-Wilk W - " + d.names[j], finite_cell(w.statistic), finite_cell(w.p_value)});
        sum += w.p_value > 0.0 ? std::pow(st::math::normal_quantile(0.5 * w.p_value), 2) : (w.p_value == 0.0 ? kInf : kNaN);
    }
    // Royston (1983): the scores are averaged and referred to a chi-square distribution whose
    // degrees of freedom allow for their correlation. The approximation covers n = 4 to 2000.
    if (n >= 4.0 && n <= 2000.0 && !std::isnan(sum)) {
        const double ln = std::log(n), nu = 0.21364 + 0.015124 * ln * ln - 0.0018034 * ln * ln * ln;
        double c = 0.0;
        for (Eigen::Index i = 0; i < d.corr.rows(); ++i) {
            for (Eigen::Index j = 0; j < i; ++j) {
                const double r = std::min(1.0, std::abs(d.corr(i, j)));  // W does not depend on the sign of a variable
                c += std::max(0.0, std::pow(r, 5) * (1.0 - 0.715 / nu * std::pow(1.0 - r, 0.715))) * 2.0 / (p * (p - 1.0));
            }
        }
        const double df = p / (1.0 + (p - 1.0) * c), h = df * sum / p, pv = std::isfinite(h) ? st::math::chi2_sf(h, df) : 0.0;
        t.rows.push_back({std::string("Royston's H"), finite_cell(h), finite_cell(pv)});
        if (std::isfinite(h)) out.scalars["royston_h"] = h;
        if (std::isfinite(pv)) out.scalars["royston_p"] = pv;
    } else {
        t.footnotes.push_back("Royston's H is available for 4 to 2000 observations.");
    }
    return t;
}

PlotSpec mv_probability_plot(const MvStudy& d) {
    static const std::array<const char*, 6> colors = {"#2563EB", "#DC2626", "#16A34A", "#9333EA", "#EA580C", "#0891B2"};
    PlotSpec plot;
    plot.key = "probability_plot";
    plot.title = "Probability Plot";
    plot.kind = PlotKind::ProbabilityPlot;
    plot.x_label = "Normal Distribution";
    plot.y_label = "Standardized Data";
    const double n = static_cast<double>(d.X.rows());
    double lo = 0.0, hi = 0.0;
    for (size_t j = 0; j < d.names.size(); ++j) {
        const auto ej = static_cast<Eigen::Index>(j);
        PlotSeries s;
        s.name = d.names[j];
        s.kind = PlotKind::Scatter;
        s.color = colors[j % colors.size()];
        for (Eigen::Index i = 0; i < d.X.rows(); ++i) {
            s.y.push_back((d.X(i, ej) - d.mean(ej)) / std::sqrt(d.S(ej, ej)));
            s.x.push_back(st::math::normal_quantile((static_cast<double>(i) + 0.625) / (n + 0.25)));
        }
        std::sort(s.y.begin(), s.y.end());
        lo = std::min({lo, s.x.front(), s.y.front()});
        hi = std::max({hi, s.x.back(), s.y.back()});
        plot.series.push_back(std::move(s));
    }
    auto line = line_series("Normal", "#1F2937");
    line.x = line.y = {lo, hi};
    plot.series.push_back(std::move(line));
    return plot;
}

std::vector<double> squared_distances(const MvStudy& d) {
    std::vector<double> t2;
    for (Eigen::Index i = 0; i < d.X.rows(); ++i) {
        const Eigen::VectorXd diff = (d.X.row(i) - d.mean).transpose();
        t2.push_back(diff.dot(d.S_inv * diff));
    }
    return t2;
}

PlotSpec t_squared_chart(const MvStudy& d, double alpha, ProcedureOutput& out) {
    const double n = static_cast<double>(d.X.rows()), p = static_cast<double>(d.names.size());
    const auto t2 = squared_distances(d);
    const double ucl = n > p + 1.0 ? (n - 1.0) * (n - 1.0) / n * st::math::beta_quantile(1.0 - alpha, 0.5 * p, 0.5 * (n - p - 1.0)) : kNaN;
    std::vector<size_t> beyond;
    std::vector<double> x;
    for (size_t i = 0; i < t2.size(); ++i) {
        x.push_back(static_cast<double>(d.rows[i]));
        if (t2[i] > ucl) beyond.push_back(i);
    }
    if (std::isfinite(ucl)) {
        out.scalars["t2_ucl"] = ucl;
        out.scalars["t2_beyond"] = static_cast<double>(beyond.size());
    }
    auto plot = make_control_chart_plot("t2_chart", "T-Squared Control Chart", "Observation", "T-Squared", x, t2, {}, 0.0,
                                        std::vector<double>(t2.size(), ucl), beyond, "T-Squared");
    std::erase_if(plot.ref_lines, [](const auto& l) { return l.value == 0.0; });
    if (std::isfinite(ucl)) plot.subtitle = "UCL = " + fmt_num(ucl) + "; points beyond the limit: " + std::to_string(beyond.size());
    return plot;
}

// Bonferroni limits per variable and elliptical regions: all variables together for the table,
// the two plotted variables for the plot.
Result<bool> add_tolerance_panes(const MvStudy& d, double confidence, double population, ProcedureOutput& out, const JobContext& job) {
    const Eigen::Index n = d.X.rows(), p = d.X.cols();
    if (n <= p + 1) return st::core::make_error(ErrorCode::InsufficientData, "Tolerance limits need more rows than variables + 1.");
    const auto c_all = ellipsoid_tolerance_factor(n, p, population, confidence, job);
    if (!c_all) return c_all.error();
    const auto c_two = p == 2 ? c_all : ellipsoid_tolerance_factor(n, 2, population, confidence, job);
    if (!c_two) return c_two.error();

    TableOutput t;
    t.key = "tolerance";
    t.title = "Multivariate Tolerance Limits";
    t.headers = {"Variable", "Lower Limit", "Upper Limit", "K"};
    const double each = 1.0 - (1.0 - confidence) / static_cast<double>(p), dn = static_cast<double>(n);
    const double k_two = tolerance_factor_two_sided(dn, population, each), k_one = tolerance_factor_one_sided(dn, population, each);
    std::vector<std::optional<double>> low(d.names.size()), high(d.names.size());
    const auto cell = [](const std::optional<double>& v) { return v ? CellValue{*v} : CellValue{std::monostate{}}; };
    for (size_t j = 0; j < d.names.size(); ++j) {
        const auto ej = static_cast<Eigen::Index>(j);
        const double sd = std::sqrt(d.S(ej, ej));
        const bool one_sided = d.lsl[j].has_value() != d.usl[j].has_value();  // bounded only on the specified side
        const double k = one_sided ? k_one : k_two;
        if (!one_sided || d.lsl[j]) low[j] = d.mean(ej) - k * sd;
        if (!one_sided || d.usl[j]) high[j] = d.mean(ej) + k * sd;
        t.rows.push_back({d.names[j], cell(low[j]), cell(high[j]), k});
    }

    TableOutput dist;
    dist.key = "distances";
    dist.title = "Distances from the Centroid";
    dist.headers = {"Row"};
    for (const auto& name : d.names) dist.headers.push_back(name);
    dist.headers.push_back("Squared Distance");
    dist.headers.push_back("Beyond Limits");
    const auto t2 = squared_distances(d);
    std::vector<bool> flagged;
    int outside_box = 0, outside_ellipse = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
        bool box = false;
        std::vector<CellValue> row = {static_cast<int64_t>(d.rows[static_cast<size_t>(i)])};
        for (size_t j = 0; j < d.names.size(); ++j) {
            const double v = d.X(i, static_cast<Eigen::Index>(j));
            box = box || (low[j] && v < *low[j]) || (high[j] && v > *high[j]);
            row.push_back(v);
        }
        const bool ellipse = t2[static_cast<size_t>(i)] > *c_all;
        outside_box += box;
        outside_ellipse += ellipse;
        flagged.push_back(box || ellipse);
        row.push_back(t2[static_cast<size_t>(i)]);
        row.push_back(std::string(ellipse ? "E" : "") + (box ? "B" : ""));
        dist.rows.push_back(std::move(row));
    }
    dist.footnotes.push_back("E: outside the elliptical region. B: beyond the Bonferroni limits.");
    const std::string level = fmt_num(100.0 * confidence, 6) + "% confidence, " + fmt_num(100.0 * population, 6) + "% of the population";
    t.footnotes.push_back("Simultaneous Bonferroni limits: " + level + ". Observations beyond them: " + std::to_string(outside_box) + ".");
    t.footnotes.push_back("Elliptical tolerance region: squared distance <= " + fmt_num(*c_all, 6) +
                          ". Observations outside it: " + std::to_string(outside_ellipse) + ".");
    t.footnotes.push_back("The elliptical region is found by simulation (100000 repetitions, fixed seed).");
    out.scalars["tolerance_c"] = *c_all;
    out.scalars["beyond_bonferroni"] = outside_box;
    out.scalars["beyond_ellipse"] = outside_ellipse;
    out.tables.push_back(std::move(t));
    out.tables.push_back(std::move(dist));

    PlotSpec plot;
    plot.key = "tolerance_region";
    plot.title = "Multivariate Tolerance Region";
    plot.subtitle = fmt_num(100.0 * confidence, 6) + "% Confidence; " + fmt_num(100.0 * population, 6) + "% Coverage";
    plot.kind = PlotKind::Scatter;
    std::vector<double> more_x, more_y;
    for (const auto* side : {&low, &high}) {
        if ((*side)[d.first]) more_x.push_back(*(*side)[d.first]);
        if ((*side)[d.second]) more_y.push_back(*(*side)[d.second]);
    }
    set_bounds(plot, d, std::sqrt(*c_two), more_x, more_y);
    PlotSeries inside, beyond;
    inside.name = "Data";
    inside.color = "#2563EB";
    beyond.name = "Beyond limits";
    beyond.color = "#DC2626";
    for (Eigen::Index i = 0; i < n; ++i) {
        auto& s = flagged[static_cast<size_t>(i)] ? beyond : inside;
        s.x.push_back(d.X(i, static_cast<Eigen::Index>(d.first)));
        s.y.push_back(d.X(i, static_cast<Eigen::Index>(d.second)));
        s.labels.push_back(std::to_string(d.rows[static_cast<size_t>(i)]));
    }
    plot.series.push_back(std::move(inside));
    if (!beyond.x.empty()) plot.series.push_back(std::move(beyond));
    plot.series.push_back(rectangle_series(plot, low[d.first], high[d.first], low[d.second], high[d.second], "Bonferroni limits", "#6B7280", "solid"));
    plot.series.push_back(ellipse_series(d, std::sqrt(*c_two), "Elliptical region", "#16A34A"));
    plot.series.push_back(rectangle_series(plot, d.lsl[d.first], d.usl[d.first], d.lsl[d.second], d.usl[d.second], "Specifications", "#DC2626", "dash"));
    out.plots.push_back(std::move(plot));
    return true;
}

// "2, 1" or two column names -> indices of the plotted variables.
std::pair<size_t, size_t> parse_plot_variables(const std::string& text, const std::vector<std::string>& names, OptionReader& opt) {
    std::vector<size_t> chosen;
    size_t pos = 0;
    while (text.find_first_not_of(" \t", pos) != std::string::npos) {
        const size_t end = std::min(text.find_first_of(",;", pos), text.size());
        std::string item = text.substr(pos, end - pos);
        const size_t b = item.find_first_not_of(" \t"), e = item.find_last_not_of(" \t");
        item = b == std::string::npos ? "" : item.substr(b, e - b + 1);
        auto at = static_cast<size_t>(std::find(names.begin(), names.end(), item) - names.begin());
        const auto number = parse_finite_number(item);
        if (at == names.size() && number && *number >= 1.0 && *number <= static_cast<double>(names.size()) && *number == std::floor(*number)) {
            at = static_cast<size_t>(*number) - 1;
        }
        if (at == names.size()) opt.fail("PlotVariables: '" + item + "' is not one of the variables.");
        chosen.push_back(at);
        if (end == text.size()) break;
        pos = end + 1;
    }
    if (chosen.empty()) return {0, 1};
    if (chosen.size() != 2 || chosen[0] == chosen[1]) {
        opt.fail("PlotVariables needs two different variables, for example: 1,2");
        return {0, 1};
    }
    return {chosen[0], chosen[1]};
}

class CapabilityMvProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPABILITYMVNEW", "Multivariate Capability Analysis",
            "SPC/Capability Analysis/Multivariate Capability", "SPC",
            "Joint probability of meeting all specification limits under a multivariate normal distribution, with DPM, Z, MCpk and MCr.",
            "Multivariate Capability Analysis.md",
            {"spc", "capability", "multivariate", "mcr", "mcpk"},
            {"CAPABILITYMV"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Quality Variables", InputKind::NumericColumnList, true, "Two or more numeric columns.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LSLList", "LSL List (comma-separated)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Lower spec limit of each variable in order; leave an entry blank for none, for example: 3,,7.5"},
            {"USLList", "USL List (comma-separated)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Upper spec limit of each variable in order; leave an entry blank for none."},
            {"BootstrapLimits", "Bootstrap Confidence Limits", OptionKind::Enum, "None", 0.0, 0.0, false, {"None", "TwoSided", "LowerBound"},
             "Confidence limits of the indices from resampled data."},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Level of the bootstrap limits."},
            {"BootstrapSamples", "Number of Subsamples", OptionKind::Int, 500, 100.0, 100000.0, true, {},
             "Resampled data sets. Start with a small number: every one needs the joint probability again."},
            {"Seed", "Random Seed", OptionKind::Int, 42, 0.0, 2147483647.0, true, {}, "The same seed gives the same limits."},
            {"NominalList", "Nominal List (comma-separated)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Target value of each variable in order; shown for reference."},
            {"SigmaShift", "Allow for a 1.5 Sigma Shift", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Adds 1.5 to Z in the Sigma Quality Level."},
            {"PlotVariables", "Variables to Plot", OptionKind::String, "", 0.0, 0.0, false, {},
             "Two names or numbers, X axis first, for example: 2,1. Blank: the first two variables."},
            {"ChartAlpha", "T-Squared Chart: Alpha (%)", OptionKind::Double, 0.27, 0.0001, 50.0, true, {}, "False alarm probability of the control limit."},
            {"ToleranceLimits", "Multivariate Tolerance Limits", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Bonferroni limits and an elliptical tolerance region, which needs a simulation."},
            {"ToleranceConfidence", "Tolerance Limits: Confidence (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Confidence level of the tolerance limits."},
            {"TolerancePopulation", "Tolerance Limits: Population (%)", OptionKind::Double, 99.0, 50.0, 99.99, true, {}, "Percentage of the population to enclose."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Multivariate Capability", OutputKind::Table, true, {}},
            {"var_table", "Fraction Beyond Specifications", OutputKind::Table, true, {}},
            {"intervals", "Bootstrap Confidence Limits", OutputKind::Table, true, {}},
            {"capability_plot", "Capability Plot", OutputKind::Plot, true, {}},
            {"ellipse", "Capability Ellipse", OutputKind::Plot, true, {}},
            {"correlation", "Correlation Matrix", OutputKind::Table, true, {}},
            {"normality", "Tests for Normality", OutputKind::Table, true, {}},
            {"probability_plot", "Probability Plot", OutputKind::Plot, true, {}},
            {"t2_chart", "T-Squared Chart", OutputKind::Plot, true, {}},
            {"tolerance", "Multivariate Tolerance Limits", OutputKind::Table, true, {}},
            {"distances", "Distances from the Centroid", OutputKind::Table, true, {}},
            {"tolerance_region", "Tolerance Region", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto mat_res = extract_numeric_matrix(db, req, "Variables", 2, 5);
        if (!mat_res) return mat_res.error();
        const auto& M = mat_res->matrix;
        const auto& names = mat_res->col_names;
        const Eigen::Index m = M.rows();
        const size_t p = names.size();

        OptionReader opt(req);
        const auto lsl = parse_limit_list("LSLList", option_text(req, "LSLList"), p, opt);
        const auto usl = parse_limit_list("USLList", option_text(req, "USLList"), p, opt);
        bool any = false;
        for (size_t j = 0; j < p; ++j) {
            any = any || lsl[j] || usl[j];
            if (lsl[j] && usl[j] && *usl[j] <= *lsl[j]) opt.fail("USL must be greater than LSL for variable " + names[j] + ".");
        }
        const std::string limits = opt.choice("BootstrapLimits", "None", {"None", "TwoSided", "LowerBound"});
        const double conf = opt.number("Confidence", 95.0, 50.0, 99.99);
        const int samples = opt.integer("BootstrapSamples", 500, 100, 100000);
        const auto seed = static_cast<uint64_t>(opt.integer("Seed", 42, 0, 2147483647));
        const auto nominal = parse_limit_list("NominalList", option_text(req, "NominalList"), p, opt);
        const double shift = opt.flag("SigmaShift", true) ? 1.5 : 0.0;
        const auto plotted = parse_plot_variables(option_text(req, "PlotVariables"), names, opt);
        const double alpha = opt.number("ChartAlpha", 0.27, 0.0001, 50.0) / 100.0;
        const bool tolerance = opt.flag("ToleranceLimits", false);
        const double tol_conf = opt.number("ToleranceConfidence", 95.0, 50.0, 99.99) / 100.0;
        const double tol_population = opt.number("TolerancePopulation", 99.0, 50.0, 99.99) / 100.0;
        if (!any) opt.fail("Enter specification limits (LSLList and/or USLList).");
        if (opt.failed()) return opt.error();

        const Eigen::RowVectorXd mean = M.colwise().mean();
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        const auto inverse = invert_covariance(S, names);
        if (!inverse) return inverse.error();
        const Eigen::VectorXd scale = S.diagonal().cwiseSqrt().cwiseInverse();
        const Eigen::MatrixXd corr = scale.asDiagonal() * S * scale.asDiagonal();

        std::vector<double> lo(p, -kInf), hi(p, kInf);
        TableOutput vt;
        vt.key = "var_table";
        vt.title = "Fraction Beyond Specifications";
        vt.headers = {"Variable", "Mean", "Std Dev", "LSL", "USL", "Observed Beyond (%)", "Estimated Beyond (%)", "Estimated DPM"};
        const auto cell = [](const std::optional<double>& v) { return v ? CellValue{*v} : CellValue{std::monostate{}}; };
        std::vector<bool> beyond(static_cast<size_t>(m), false);
        for (size_t j = 0; j < p; ++j) {
            const auto ej = static_cast<Eigen::Index>(j);
            if (lsl[j]) lo[j] = (*lsl[j] - mean(ej)) * scale(ej);
            if (usl[j]) hi[j] = (*usl[j] - mean(ej)) * scale(ej);
            int count = 0;
            for (Eigen::Index i = 0; i < m; ++i) {
                if ((lsl[j] && M(i, ej) < *lsl[j]) || (usl[j] && M(i, ej) > *usl[j])) {
                    ++count;
                    beyond[static_cast<size_t>(i)] = true;
                }
            }
            const double q = st::math::normal_cdf(lo[j]) + st::math::normal_cdf(-hi[j]);
            vt.rows.push_back({names[j], mean(ej), 1.0 / scale(ej), cell(lsl[j]), cell(usl[j]),
                               100.0 * count / static_cast<double>(m), 100.0 * q, 1e6 * q});
        }
        auto joint = mvn_outside_box(corr, lo, hi, job);
        if (!joint) return joint.error();
        const double q = joint->outside;
        const double pct_out = 100.0 * static_cast<double>(std::count(beyond.begin(), beyond.end(), true)) /
                               static_cast<double>(m);
        vt.rows.push_back({std::string("Joint"), std::monostate{}, std::monostate{}, std::monostate{}, std::monostate{},
                           pct_out, 100.0 * q, 1e6 * q});

        ProcedureOutput out;
        out.procedure_id = "CAPABILITYMVNEW";
        out.title = "Multivariate Capability Analysis";
        out.scalars["dpm"] = 1e6 * q;
        out.scalars["pct_in_spec"] = 100.0 - pct_out;
        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Variables (p)", static_cast<int64_t>(p)},
            {"Observations (m)", static_cast<int64_t>(m)},
            {"Observed Beyond Spec (%)", pct_out},
            {"Estimated Beyond Spec (%)", 100.0 * q},
            {"Estimated DPM", 1e6 * q},
            {"Standard Error of DPM (integration)", 1e6 * joint->standard_error}
        };
        out.alert_status = "ok";
        std::string indices = "Z not computable";
        if (const auto z = z_from_tail(q)) {
            // Indices based on 6-sigma limits: MCpk = Z / (k/2), MCr = 100 (k/2) / Z with k = 6.
            const double mcpk = *z / 3.0;
            out.scalars["z"] = *z;
            out.scalars["sql"] = *z + shift;
            out.scalars["mcpk"] = mcpk;
            kv.push_back({"Z", *z});
            kv.push_back({shift > 0.0 ? "Sigma Quality Level (Z + 1.5)" : "Sigma Quality Level (Z)", *z + shift});
            kv.push_back({"MCpk", mcpk});
            if (*z > 0.0) {
                out.scalars["mcr"] = 100.0 / mcpk;
                kv.push_back({"MCr", 100.0 / mcpk});
            }
            out.alert_status = (mcpk < 1.0) ? "alert" : (mcpk < 1.33 ? "warning" : "ok");
            indices = "Z=" + fmt_num(*z) + ", MCpk=" + fmt_num(mcpk);
        } else if (q >= 1.0) {
            out.alert_status = "alert";
        }
        out.analysis_summary = "Multivariate capability (" + std::to_string(p) + " variables): estimated DPM=" +
                               fmt_num(1e6 * q, 6) + ", " + indices + ".";
        out.tables.push_back(make_kv_table("summary", "Multivariate Capability Summary", kv, out.analysis_summary));
        if (std::any_of(nominal.begin(), nominal.end(), [](const auto& v) { return v.has_value(); })) {
            vt.headers.push_back("Nominal");
            for (size_t j = 0; j < p; ++j) vt.rows[j].push_back(cell(nominal[j]));
            vt.rows.back().push_back(std::monostate{});
        }
        out.tables.push_back(std::move(vt));
        if (limits != "None") {
            auto table = bootstrap_table(M, lsl, usl, q, limits == "TwoSided", conf, samples, seed, shift, out, job);
            if (!table) return table.error();
            out.tables.push_back(std::move(*table));
        }

        MvStudy study{M, names, {}, lsl, usl, mean, S, *inverse, corr, plotted.first, plotted.second};
        for (size_t row : mat_res->row_indices) study.rows.push_back(row + 1);
        add_capability_plots(study, 1e6 * q, out);
        out.tables.push_back(correlation_table(study));
        out.tables.push_back(normality_table(study, out));
        out.plots.push_back(mv_probability_plot(study));
        out.plots.push_back(t_squared_chart(study, alpha, out));
        if (tolerance) {
            const auto done = add_tolerance_panes(study, tol_conf, tol_population, out, job);
            if (!done) return done.error();
        }
        return out;
    }

private:
    // Percentile bootstrap: rows are drawn with replacement and the joint probability recomputed.
    // MCpk, MCr, Z and SQL are monotone functions of DPM, so only DPM needs percentiles.
    static Result<TableOutput> bootstrap_table(const Eigen::MatrixXd& M, const std::vector<std::optional<double>>& lsl,
                                               const std::vector<std::optional<double>>& usl, double q, bool two_sided, double conf,
                                               int samples, uint64_t seed, double shift, ProcedureOutput& out, const JobContext& job) {
        const Eigen::Index n = M.rows(), p = M.cols();
        std::mt19937_64 rng(seed);
        std::vector<double> draws;
        Eigen::MatrixXd R(n, p);
        for (int b = 0; b < samples; ++b) {
            if (b % std::max(1, samples / 100) == 0) job.report_progress(static_cast<double>(b) / samples, "Bootstrap");
            job.throw_if_cancelled();
            for (Eigen::Index i = 0; i < n; ++i) R.row(i) = M.row(static_cast<Eigen::Index>(rng() % static_cast<uint64_t>(n)));
            const Eigen::RowVectorXd mean = R.colwise().mean();
            const Eigen::MatrixXd S = st::math::covariance_matrix(R);
            if (!(S.diagonal().minCoeff() > 0.0)) continue;
            const Eigen::VectorXd scale = S.diagonal().cwiseSqrt().cwiseInverse();
            std::vector<double> lo(static_cast<size_t>(p), -kInf), hi(static_cast<size_t>(p), kInf);
            for (Eigen::Index j = 0; j < p; ++j) {
                const auto sj = static_cast<size_t>(j);
                if (lsl[sj]) lo[sj] = (*lsl[sj] - mean(j)) * scale(j);
                if (usl[sj]) hi[sj] = (*usl[sj] - mean(j)) * scale(j);
            }
            const auto joint = mvn_outside_box(scale.asDiagonal() * S * scale.asDiagonal(), lo, hi, job, 256);
            if (joint) draws.push_back(joint->outside);
        }
        TableOutput t;
        t.key = "intervals";
        t.title = fmt_num(conf, 6) + (two_sided ? "% Confidence Intervals" : "% Confidence Bounds") + " - Bootstrap Method (" +
                  std::to_string(samples) + " subsamples)";
        t.headers = {"Index", "Estimate", "Lower Limit", "Upper Limit"};
        if (static_cast<double>(draws.size()) < 0.95 * samples) {
            t.summary_text = "Not available: the covariance matrix is singular in " + std::to_string(samples - static_cast<int>(draws.size())) +
                             " of the subsamples. More observations are needed.";
            return t;
        }
        std::sort(draws.begin(), draws.end());
        const double alpha = (100.0 - conf) / (two_sided ? 2.0 : 1.0);
        const double q_low = two_sided ? st::math::percentile_sorted(draws, alpha) : kNaN;
        const double q_high = st::math::percentile_sorted(draws, 100.0 - alpha);
        const auto add = [&](const std::string& name, const std::string& key, double estimate, double low, double high) {
            t.rows.push_back({name, finite_cell(estimate), finite_cell(low), finite_cell(high)});
            if (std::isfinite(low)) out.scalars[key + "_lower"] = low;
            if (std::isfinite(high)) out.scalars[key + "_upper"] = high;
        };
        // A high DPM corresponds to low values of the other indices.
        const double z = score(q), z_low = score(q_high), z_high = score(q_low);
        const auto ratio = [](double v) { return v > 0.0 ? 300.0 / v : kNaN; };  // MCr = 100 / MCpk
        add("MCpk", "mcpk", z / 3.0, z_low / 3.0, z_high / 3.0);
        add("MCr", "mcr", ratio(z), ratio(z_high), ratio(z_low));
        add("DPM", "dpm", 1e6 * q, 1e6 * q_low, 1e6 * q_high);
        add("Z", "z", z, z_low, z_high);
        add("SQL", "sql", z + shift, z_low + shift, z_high + shift);
        if (!two_sided) t.footnotes.push_back("For DPM and MCr the bound on quality is an upper limit.");
        t.footnotes.push_back("Rows drawn with replacement, percentile method, seed " + std::to_string(seed) + ".");
        return t;
    }
};

// =============================================================================
// 4. ATTCAPABILITY1 — Attribute Capability (Percent Defective)
// =============================================================================
class AttCapability1Proc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ATTCAPABILITY1", "Capability Analysis (% Defective)",
            "SPC/Capability Analysis/Attributes (Percent Defective)", "SPC",
            "Binomial attribute capability: % defective, yield, DPMO, and sigma level with exact confidence limits.",
            "Capability Analysis (Percent Defective).md",
            {"spc", "capability", "attribute", "dpmo", "yield", "binomial"},
            {"ATTCAP1"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Defective Count", InputKind::NumericColumn, true, "Number of defective units per sample.", ""},
            {"SampleSize", "Sample Size Column", InputKind::NumericColumn, false, "Optional sample size column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SampleSize", "Fixed Sample Size", OptionKind::Double, 100.0, 1.0, 1e9, true, {}, "Fixed sample size."},
            {"Confidence", "Confidence Level", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Confidence level for CI."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "Attribute Capability", OutputKind::Table, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const double conf = opt.number("Confidence", 0.95, 0.5, 0.9999);
        if (opt.failed()) return opt.error();
        auto d = extract_count_and_size(db, req, CountKind::Defectives, 100.0);
        if (!d) return d.error();
        const double total_x = std::accumulate(d->count.begin(), d->count.end(), 0.0);
        const double total_n = std::accumulate(d->size.begin(), d->size.end(), 0.0);
        const double alpha = 1.0 - conf;

        const double p = total_x / total_n;
        const double dpmo = p * 1e6;
        const auto z_bench = z_from_tail(p);  // undefined when none or all items are defective
        // Clopper-Pearson exact binomial CI via Beta quantiles
        const double ci_lo = (total_x > 0.0) ? st::math::beta_quantile(alpha * 0.5, total_x, total_n - total_x + 1.0) : 0.0;
        const double ci_hi = (total_x < total_n) ? st::math::beta_quantile(1.0 - alpha * 0.5, total_x + 1.0, total_n - total_x) : 1.0;

        ProcedureOutput out;
        out.procedure_id = "ATTCAPABILITY1";
        out.title = "Capability Analysis (% Defective)";
        out.scalars["p_defective"] = p;
        out.scalars["pct_defective"] = p * 100.0;
        out.scalars["yield"] = (1.0 - p) * 100.0;
        out.scalars["dpmo"] = dpmo;
        out.scalars["ci_lower_pct"] = ci_lo * 100.0;
        out.scalars["ci_upper_pct"] = ci_hi * 100.0;
        if (z_bench) {
            out.scalars["z_bench"] = *z_bench;
            out.scalars["sigma_level"] = *z_bench + 1.5;
            out.alert_status = (*z_bench < 1.5) ? "alert" : (*z_bench < 3.0 ? "warning" : "ok");
        } else {
            out.alert_status = (p > 0.0) ? "alert" : "ok";
        }
        out.analysis_summary = "Percent defective = " + fmt_num(p * 100.0) + "%, DPMO = " +
                               fmt_num(dpmo, 6) + ", Z-bench " +
                               (z_bench ? "= " + fmt_num(*z_bench) : std::string("not computable")) + ".";

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Total Defectives", total_x},
            {"Total Inspected", total_n},
            {"% Defective", p * 100.0},
            {"% Defective CI Lower", ci_lo * 100.0},
            {"% Defective CI Upper", ci_hi * 100.0},
            {"First-Pass Yield (%)", (1.0 - p) * 100.0},
            {"DPMO (PPM)", dpmo}
        };
        if (z_bench) {
            kv.push_back({"Z-Bench", *z_bench});
            kv.push_back({"Sigma Level (Z + 1.5)", *z_bench + 1.5});
        }
        out.tables.push_back(make_kv_table("summary", "Percent Defective Capability", kv, out.analysis_summary));
        return out;
    }
};

// =============================================================================
// 5. ATTCAPABILITY2 — Attribute Capability (Defects Per Unit)
// =============================================================================
class AttCapability2Proc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ATTCAPABILITY2", "Capability Analysis (Defects Per Unit)",
            "SPC/Capability Analysis/Attributes (Defects Per Unit)", "SPC",
            "Poisson defect-rate capability: DPU, DPO, DPMO, rolled throughput yield, and sigma level.",
            "Capability Analysis (Defects Per Unit).md",
            {"spc", "capability", "attribute", "dpu", "dpmo", "poisson"},
            {"ATTCAP2"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Defect Counts", InputKind::NumericColumn, true, "Number of defects per sample.", ""},
            {"SampleSize", "Units Column", InputKind::NumericColumn, false, "Optional units per sample.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SampleSize", "Fixed Units per Sample", OptionKind::Double, 1.0, 0.001, 1e9, true, {}, "Fixed units."},
            {"OpportunitiesPerUnit", "Opportunities per Unit", OptionKind::Double, 1.0, 1e-6, 1e12, true, {}, "Defect opportunities per unit."},
            {"Confidence", "Confidence Level", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Confidence level for the interval of the defect rate."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "DPU Capability", OutputKind::Table, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const double conf = opt.number("Confidence", 0.95, 0.5, 0.9999);
        const double opp = opt.number("OpportunitiesPerUnit", 1.0, 1e-6, 1e12);
        if (opt.failed()) return opt.error();
        auto d = extract_count_and_size(db, req, CountKind::Defects, 1.0);
        if (!d) return d.error();
        const double total_c = std::accumulate(d->count.begin(), d->count.end(), 0.0);
        const double total_u = std::accumulate(d->size.begin(), d->size.end(), 0.0);
        const double alpha = 1.0 - conf;

        const double dpu = total_c / total_u;
        const double dpo = dpu / opp;
        const double fty = std::exp(-dpu);  // Poisson P(0 defects)
        // Exact Poisson interval for the defect rate.
        const double ci_lo = (total_c > 0.0) ? 0.5 * st::math::chi2_quantile(alpha * 0.5, 2.0 * total_c) / total_u : 0.0;
        const double ci_hi = 0.5 * st::math::chi2_quantile(1.0 - alpha * 0.5, 2.0 * total_c + 2.0) / total_u;
        // More than one defect per opportunity contradicts the opportunity count, so DPMO is not a proportion.
        const bool dpo_valid = dpo <= 1.0;
        const auto z_bench = dpo_valid ? z_from_tail(dpo) : std::nullopt;

        ProcedureOutput out;
        out.procedure_id = "ATTCAPABILITY2";
        out.title = "Capability Analysis (Defects Per Unit)";
        out.scalars["dpu"] = dpu;
        out.scalars["dpo"] = dpo;
        out.scalars["dpu_ci_lower"] = ci_lo;
        out.scalars["dpu_ci_upper"] = ci_hi;
        out.scalars["fty_pct"] = fty * 100.0;
        if (dpo_valid) out.scalars["dpmo"] = dpo * 1e6;
        if (z_bench) {
            out.scalars["z_bench"] = *z_bench;
            out.alert_status = (*z_bench < 1.5) ? "alert" : (*z_bench < 3.0 ? "warning" : "ok");
        } else {
            out.alert_status = (dpu > 0.0) ? "alert" : "ok";
        }
        if (!dpo_valid) {
            out.warnings.push_back("There is more than one defect per opportunity, so DPMO and Z are not computed. "
                                   "Check OpportunitiesPerUnit.");
        }
        out.analysis_summary = "DPU=" + fmt_num(dpu) + ", DPMO " +
                               (dpo_valid ? "= " + fmt_num(dpo * 1e6, 6) : std::string("not computable")) +
                               ", First-Time Yield=" + fmt_num(fty * 100.0) + "%.";

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Total Defects", total_c},
            {"Total Units", total_u},
            {"Opportunities / Unit", opp},
            {"DPU (Defects / Unit)", dpu},
            {"DPU CI Lower", ci_lo},
            {"DPU CI Upper", ci_hi},
            {"DPO (Defects / Opportunity)", dpo},
            {"Poisson First-Time Yield (%)", fty * 100.0}
        };
        if (dpo_valid) kv.push_back({"DPMO", dpo * 1e6});
        if (z_bench) {
            kv.push_back({"Z-Bench", *z_bench});
            kv.push_back({"Sigma Level (Z + 1.5)", *z_bench + 1.5});
        }
        out.tables.push_back(make_kv_table("summary", "DPU Capability Summary", kv, out.analysis_summary));
        return out;
    }
};

// =============================================================================
// 6. MVTOLERANCE — Multivariate Tolerance Limits / Ellipsoid
// =============================================================================
class MvToleranceProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MVTOLERANCE", "Multivariate Tolerance Limits",
            "SPC/Capability Analysis/Multivariate Tolerance Region", "SPC",
            "Multivariate normal tolerance ellipsoid (Krishnamoorthy-Mathew simulation) and simultaneous Bonferroni tolerance limits.",
            "Multivariate Tolerance Limits.md",
            {"spc", "tolerance", "multivariate", "ellipsoid"},
            {"MVTOL"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Process Variables", InputKind::NumericColumnList, true, "Two or more numeric columns.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Coverage", "Population Coverage (P)", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Proportion of population to enclose."},
            {"Confidence", "Confidence Level (1 - alpha)", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Confidence level."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Tolerance Region Summary", OutputKind::Table, true, {}},
            {"limits", "Simultaneous Tolerance Limits", OutputKind::Table, true, {}},
            {"axes", "Ellipsoid Principal Axes", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto mat_res = extract_numeric_matrix(db, req, "Variables", 2, 5);
        if (!mat_res) return mat_res.error();
        const auto& M = mat_res->matrix;
        const Eigen::Index n = M.rows();
        const Eigen::Index p = M.cols();
        if (n <= p + 1) return st::core::make_error(ErrorCode::InsufficientData, "Need more rows than variables + 1.");

        OptionReader opt(req);
        const double P = opt.number("Coverage", 0.95, 0.5, 0.9999);
        const double conf = opt.number("Confidence", 0.95, 0.5, 0.9999);
        if (opt.failed()) return opt.error();
        const double dn = static_cast<double>(n);
        const double dp = static_cast<double>(p);

        const Eigen::RowVectorXd mean = M.colwise().mean();
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        const auto S_inv = invert_covariance(S, mat_res->col_names);
        if (!S_inv) return S_inv.error();
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S);
        if (es.info() != Eigen::Success) return st::core::make_error(ErrorCode::SingularMatrix, "Eigendecomposition failed.");

        const auto c2_res = ellipsoid_tolerance_factor(n, p, P, conf, job);
        if (!c2_res) return c2_res.error();
        const double c2 = *c2_res;
        const double c = std::sqrt(c2);
        // Two-sided normal tolerance factor (Howe) at the Bonferroni confidence level.
        const double z = -st::math::normal_quantile(0.5 * (1.0 - P));
        const double k_bonf = z * std::sqrt((dn - 1.0) * (1.0 + 1.0 / dn) /
                                            st::math::chi2_quantile((1.0 - conf) / dp, dn - 1.0));

        TableOutput limits;
        limits.key = "limits";
        limits.title = "Simultaneous Bonferroni Tolerance Limits";
        limits.headers = {"Variable", "Mean", "Std Dev", "Lower Limit", "Upper Limit"};
        for (Eigen::Index j = 0; j < p; ++j) {
            const double sd = std::sqrt(S(j, j));
            limits.rows.push_back({mat_res->col_names[static_cast<size_t>(j)], mean(j), sd,
                                   mean(j) - k_bonf * sd, mean(j) + k_bonf * sd});
        }
        int inside = 0, beyond_limits = 0;
        for (Eigen::Index i = 0; i < n; ++i) {
            const Eigen::VectorXd diff = (M.row(i) - mean).transpose();
            if (diff.dot(*S_inv * diff) <= c2) ++inside;
            if ((diff.array().abs() > k_bonf * S.diagonal().array().sqrt()).any()) ++beyond_limits;
        }

        TableOutput ax;
        ax.key = "axes";
        ax.title = "Ellipsoid Principal Axes";
        ax.headers = {"Axis", "Eigenvalue", "Semi-Axis Length"};
        for (const auto& name : mat_res->col_names) ax.headers.push_back("Direction: " + name);
        for (Eigen::Index j = p - 1; j >= 0; --j) {
            const double eig = std::max(0.0, es.eigenvalues()(j));
            std::vector<CellValue> row = {static_cast<int64_t>(p - j), eig, c * std::sqrt(eig)};
            for (Eigen::Index l = 0; l < p; ++l) row.push_back(es.eigenvectors()(l, j));
            ax.rows.push_back(std::move(row));
        }

        ProcedureOutput out;
        out.procedure_id = "MVTOLERANCE";
        out.title = "Multivariate Tolerance Limits";
        out.scalars["tolerance_c2"] = c2;
        out.scalars["tolerance_c"] = c;
        out.scalars["bonferroni_k"] = k_bonf;
        out.scalars["beyond_bonferroni"] = static_cast<double>(beyond_limits);
        out.scalars["coverage"] = P;
        out.scalars["confidence"] = conf;
        out.scalars["pct_inside"] = 100.0 * static_cast<double>(inside) / dn;
        out.alert_status = "ok";
        out.analysis_summary = "Multivariate tolerance ellipsoid (" + fmt_num(P * 100.0, 4) + "% coverage, " +
                               fmt_num(conf * 100.0, 4) + "% conf): c^2 = " + fmt_num(c2) +
                               ", " + fmt_num(out.scalars["pct_inside"]) + "% of observations enclosed.";

        out.tables.push_back(make_kv_table("summary", "Multivariate Tolerance Summary", {
            {"Variables (p)", static_cast<int64_t>(p)},
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Target Coverage (P)", P},
            {"Confidence Level", conf},
            {"Tolerance Factor (c^2)", c2},
            {"Semi-Axis Multiplier (c)", c},
            {"Observed % Inside Ellipsoid", out.scalars["pct_inside"]},
            {"Bonferroni Factor (K)", k_bonf},
            {"Observations Beyond Bonferroni Limits", static_cast<int64_t>(beyond_limits)}
        }, out.analysis_summary));
        out.tables.push_back(std::move(limits));
        out.tables.push_back(std::move(ax));
        return out;
    }
};

}  // namespace

void register_capability_procs(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<Capability1Proc>());
    registry.register_procedure(std::make_shared<Capability2Proc>());
    registry.register_procedure(std::make_shared<CapabilityMvProc>());
    registry.register_procedure(std::make_shared<AttCapability1Proc>());
    registry.register_procedure(std::make_shared<AttCapability2Proc>());
    registry.register_procedure(std::make_shared<MvToleranceProc>());
}

}  // namespace st::proc::spc
