// =============================================================================
//  forecast_life_sim.cpp — MC_RNG, MC_GENERAL, MC_ARIMA, MVNORM_RNG, KRIGING
// =============================================================================

#include "forecast_life_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::fl_detail {
namespace {

using namespace st::engine;

// Triangular(a, c, b) inverse CDF sampling via StatRng.
double sample_triangular(st::math::StatRng& rng, double a, double c, double b) {
    if (b <= a) return a;
    c = std::clamp(c, a, b);
    const double u = rng.uniform(0.0, 1.0);
    const double fc = (c - a) / (b - a);
    if (u < fc) {
        return a + std::sqrt(u * (b - a) * (c - a));
    }
    return b - std::sqrt((1.0 - u) * (b - a) * (b - c));
}

// Meaning, default and valid range of the parameters of every MC_RNG distribution
struct RngParam {
    const char* name;
    double fallback;
    enum Rule { Any, Positive, NonNegative, Probability, ProbabilityAbove0, PositiveInteger } rule;
};
struct RngDistribution {
    const char* key;
    std::vector<RngParam> params;
};

const std::vector<RngDistribution>& rng_distributions() {
    static const std::vector<RngDistribution> kTable = {
        {"normal", {{"Mean", 0.0, RngParam::Any}, {"Standard deviation", 1.0, RngParam::NonNegative}}},
        {"lognormal", {{"Mean of ln(X)", 0.0, RngParam::Any}, {"Standard deviation of ln(X)", 1.0, RngParam::NonNegative}}},
        {"uniform", {{"Minimum", 0.0, RngParam::Any}, {"Maximum", 1.0, RngParam::Any}}},
        {"exponential", {{"Rate", 1.0, RngParam::Positive}}},
        {"weibull", {{"Shape", 1.5, RngParam::Positive}, {"Scale", 1.0, RngParam::Positive}}},
        {"gamma", {{"Shape", 2.0, RngParam::Positive}, {"Scale", 1.0, RngParam::Positive}}},
        {"beta", {{"Alpha", 2.0, RngParam::Positive}, {"Beta", 5.0, RngParam::Positive}}},
        {"chisquared", {{"Degrees of freedom", 5.0, RngParam::Positive}}},
        {"studentt", {{"Degrees of freedom", 10.0, RngParam::Positive}}},
        {"fisherf", {{"Numerator degrees of freedom", 5.0, RngParam::Positive}, {"Denominator degrees of freedom", 10.0, RngParam::Positive}}},
        {"cauchy", {{"Location", 0.0, RngParam::Any}, {"Scale", 1.0, RngParam::Positive}}},
        {"laplace", {{"Location", 0.0, RngParam::Any}, {"Scale", 1.0, RngParam::Positive}}},
        {"logistic", {{"Location", 0.0, RngParam::Any}, {"Scale", 1.0, RngParam::Positive}}},
        {"triangular", {{"Minimum", 0.0, RngParam::Any}, {"Mode", 1.0, RngParam::Any}, {"Maximum", 2.0, RngParam::Any}}},
        {"poisson", {{"Mean", 3.0, RngParam::Positive}}},
        {"binomial", {{"Number of trials", 10.0, RngParam::PositiveInteger}, {"Probability of success", 0.5, RngParam::Probability}}},
        {"geometric", {{"Probability of success", 0.5, RngParam::ProbabilityAbove0}}},
        {"negativebinomial", {{"Number of successes", 5.0, RngParam::PositiveInteger}, {"Probability of success", 0.5, RngParam::ProbabilityAbove0}}},
    };
    return kTable;
}

// Reason why a parameter value is not allowed; empty when it is fine.
std::string rng_param_problem(const RngParam& p, double v) {
    const auto must = [&](const char* what) { return std::string(p.name) + " must be " + what + ", not " + fmt_num(v, 6) + "."; };
    if (!std::isfinite(v)) return must("a number");
    switch (p.rule) {
        case RngParam::Any: break;
        case RngParam::Positive: if (!(v > 0.0)) return must("greater than 0"); break;
        case RngParam::NonNegative: if (v < 0.0) return must("0 or more"); break;
        case RngParam::Probability: if (v < 0.0 || v > 1.0) return must("between 0 and 1"); break;
        case RngParam::ProbabilityAbove0: if (v <= 0.0 || v > 1.0) return must("above 0 and at most 1"); break;
        case RngParam::PositiveInteger: if (v < 1.0 || v > 1e9 || v != std::floor(v)) return must("a whole number of at least 1"); break;
    }
    return {};
}

// -----------------------------------------------------------------------------
// 16. MC_RNG — Monte Carlo Random Number Generation (18 distributions)
// -----------------------------------------------------------------------------
class McRngProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MC_RNG",
            "Monte Carlo Simulation (Random Number Generation)",
            "Tools/Monte Carlo/Random Number Generation",
            "Tools",
            "Generates pseudo-random variates from 18 continuous and discrete distributions "
            "using StatRng, with summary statistics, percentiles, histogram, and saveable column.",
            "Monte Carlo Simulation (Random Number Generation).md",
            {"monte-carlo", "rng", "simulation", "random", "distribution"},
            {"RNG", "SIMULATE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Distribution", "Distribution", OptionKind::Enum, "Normal", 0.0, 0.0, false,
             {"Normal", "Lognormal", "Uniform", "Exponential", "Weibull", "Gamma", "Beta",
              "ChiSquared", "StudentT", "FisherF", "Cauchy", "Laplace", "Logistic",
              "Triangular", "Poisson", "Binomial", "Geometric", "NegativeBinomial"},
             "Probability distribution family"},
            {"N", "Sample Size", OptionKind::Int, 1000, 1.0, 1000000.0, true, {},
             "Number of random values to generate"},
            {"Param1", "Parameter 1", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Mean / minimum / location / rate / shape / degrees of freedom / trials / probability. Empty = usual value of the distribution"},
            {"Param2", "Parameter 2", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Standard deviation / maximum / scale / mode / second degrees of freedom / probability"},
            {"Param3", "Parameter 3 (Triangular maximum)", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Maximum of the triangular distribution"},
            {"Seed", "Random Seed", OptionKind::Int, 42, 0.0, 2147483647.0, true, {},
             "Deterministic PRNG seed"},
            {"SaveName", "Output Column Name", OptionKind::String, "RANDOM", 0.0, 0.0, false, {},
             "Column name for saveable output"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Generated Sample Summary", OutputKind::Table, true, {}},
            {"percentiles", "Sample Percentiles", OutputKind::Table, true, {}},
            {"histogram", "Histogram of Generated Values", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"samples", "Generated Random Numbers", "RANDOM", "Column of simulated variates"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const std::string dist_raw = req.option_str("Distribution", "Normal");
        const std::string dist = to_lower_copy(dist_raw);
        const int n_int = req.option_int("N", 1000);
        if (n_int < 1 || n_int > 1000000) return invalid_arg("Sample size must be from 1 to 1000000");
        const auto n = static_cast<size_t>(n_int);
        const uint64_t seed = static_cast<uint64_t>(std::max(0, req.option_int("Seed", 42)));
        const std::string save_name = req.option_str("SaveName", "RANDOM");

        const auto& table = rng_distributions();
        const auto entry = std::find_if(table.begin(), table.end(), [&](const RngDistribution& d) { return dist == d.key; });
        if (entry == table.end()) return invalid_arg("Unsupported distribution: " + dist_raw);
        std::vector<double> par;
        std::string par_text;
        std::vector<std::string> warnings;
        for (size_t j = 0; j < 3; ++j) {
            const std::string key = "Param" + std::to_string(j + 1);
            const double given = req.option_double(key, kNaN);
            if (j >= entry->params.size()) {
                if (!std::isnan(given)) warnings.push_back("Parameter " + std::to_string(j + 1) + " is not used by the " + dist_raw + " distribution.");
                continue;
            }
            const RngParam& spec = entry->params[j];
            par.push_back(std::isnan(given) ? spec.fallback : given);
            if (const auto problem = rng_param_problem(spec, par.back()); !problem.empty()) return invalid_arg(dist_raw + ": " + problem);
            par_text += (j > 0 ? ", " : "") + std::string(spec.name) + " = " + fmt_num(par.back(), 6);
        }
        if (dist == "uniform" && !(par[0] < par[1])) return invalid_arg("Uniform: the minimum must be below the maximum (" + par_text + ").");
        if (dist == "triangular" && !(par[0] <= par[1] && par[1] <= par[2] && par[0] < par[2])) {
            return invalid_arg("Triangular: minimum <= mode <= maximum is required (" + par_text + ").");
        }

        st::math::StatRng rng(seed);
        std::vector<double> vals(n, 0.0);
        const auto fill = [&](auto&& draw) {
            for (size_t i = 0; i < n; ++i) {
                if (i % 65536 == 0) job.throw_if_cancelled();
                vals[i] = static_cast<double>(draw());
            }
        };
        const double a = par[0], b = par.size() > 1 ? par[1] : 0.0;
        if (dist == "normal") fill([&] { return rng.normal(a, b); });
        else if (dist == "lognormal") fill([&] { return rng.lognormal(a, b); });
        else if (dist == "uniform") fill([&] { return rng.uniform(a, b); });
        else if (dist == "exponential") fill([&] { return rng.exponential(a); });
        else if (dist == "weibull") fill([&] { return rng.weibull(a, b); });
        else if (dist == "gamma") fill([&] { return rng.gamma(a, b); });
        else if (dist == "beta") fill([&] { return rng.beta(a, b); });
        else if (dist == "chisquared") fill([&] { return rng.chi2(a); });
        else if (dist == "studentt") fill([&] { return rng.student_t(a); });
        else if (dist == "fisherf") fill([&] { return rng.fisher_f(a, b); });
        else if (dist == "cauchy") fill([&] { return rng.cauchy(a, b); });
        else if (dist == "laplace") fill([&] { return rng.laplace(a, b); });
        else if (dist == "logistic") fill([&] { return rng.logistic(a, b); });
        else if (dist == "triangular") fill([&] { return sample_triangular(rng, a, b, par[2]); });
        else if (dist == "poisson") fill([&] { return rng.poisson(a); });
        else if (dist == "binomial") fill([&] { return rng.binomial(static_cast<int64_t>(a), b); });
        else if (dist == "geometric") fill([&] { return rng.geometric(a); });
        else fill([&] { return rng.negative_binomial(static_cast<int64_t>(a), b); });

        const auto stats = st::math::compute_summary_stats(vals);
        const auto sorted = st::math::clean_and_sort(vals);

        ProcedureOutput out;
        out.warnings = warnings;
        out.procedure_id = "MC_RNG";
        out.title = "Random Number Generation: " + dist_raw + " (n=" + std::to_string(n) + ")";
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["mean"] = stats.mean;
        out.scalars["stddev"] = stats.stddev;
        out.scalars["median"] = stats.median;
        out.scalars["min"] = stats.minimum;
        out.scalars["max"] = stats.maximum;
        out.analysis_summary = "Generated " + std::to_string(n) + " " + dist_raw +
            " variates with " + par_text + " (seed=" + std::to_string(seed) + "): mean = " + fmt_num(stats.mean) +
            ", SD = " + fmt_num(stats.stddev) + ", median = " + fmt_num(stats.median) + ".";

        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Sample Summary Statistics";
            t.headers = {"Statistic", "Value"};
            t.rows = {
                {cell_str("Distribution"), cell_str(dist_raw)},
                {cell_str("Parameters"), cell_str(par_text)},
                {cell_str("Sample Size"), cell_int(static_cast<int64_t>(stats.count))},
                {cell_str("Seed"), cell_int(static_cast<int64_t>(seed))},
                {cell_str("Mean"), cell_num(stats.mean)},
                {cell_str("Std. Deviation"), cell_num(stats.stddev)},
                {cell_str("Median"), cell_num(stats.median)},
                {cell_str("Minimum"), cell_num(stats.minimum)},
                {cell_str("Maximum"), cell_num(stats.maximum)},
                {cell_str("Skewness"), cell_num(stats.skewness)},
                {cell_str("Kurtosis"), cell_num(stats.kurtosis)}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("percentiles") && !sorted.empty()) {
            TableOutput t;
            t.key = "percentiles";
            t.title = "Sample Percentiles";
            t.headers = {"Percentile (%)", "Value"};
            for (double p : {1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0}) {
                t.rows.push_back({cell_num(p), cell_num(st::math::percentile_sorted(sorted, p))});
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("histogram")) {
            const auto h = st::math::compute_histogram(vals);
            PlotSpec p;
            p.key = "histogram";
            p.title = "Histogram: " + dist_raw;
            p.kind = PlotKind::Histogram;
            p.x_label = save_name;
            p.y_label = "Frequency";
            PlotSeries s;
            s.name = "Count";
            s.kind = PlotKind::Histogram;
            s.x = h.midpoints;
            s.y.reserve(h.counts.size());
            for (size_t c : h.counts) s.y.push_back(static_cast<double>(c));
            s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        out.saveable_columns.push_back({"samples", st::model::Column::make_numeric(save_name, vals, dist_raw)});
        return out;
    }
};

// -----------------------------------------------------------------------------
// 17. MC_GENERAL — General Monte Carlo Error/Uncertainty Propagation
// -----------------------------------------------------------------------------
class McGeneralProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MC_GENERAL",
            "Monte Carlo Simulation (General Simulation Models)",
            "Tools/Monte Carlo/General Simulation Models",
            "Tools",
            "Propagates uncertainty through linear or nonlinear combinations of simulated "
            "Normal, Uniform, or Triangular input variables, with sensitivity correlations and spec-limit probabilities.",
            "Monte Carlo Simulation (General Simulation Models).md",
            {"monte-carlo", "propagation", "uncertainty", "sensitivity", "tornado", "simulation"},
            {"MC_PROPAGATION"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Model", "Combination Model", OptionKind::Enum, "LinearSum", 0.0, 0.0, false,
             {"LinearSum", "Product", "Quotient", "Euclidean", "Difference"},
             "Functional relationship Y = f(X1, X2, ...)"},
            {"N", "Simulations", OptionKind::Int, 2000, 10.0, 500000.0, true, {},
             "Number of Monte Carlo trials"},
            {"Seed", "Random Seed", OptionKind::Int, 42, 0.0, 2147483647.0, true, {},
             "Deterministic PRNG seed"},
            {"X1Dist", "X1 Distribution", OptionKind::Enum, "Normal", 0.0, 0.0, false,
             {"Normal", "Uniform", "Triangular"}, "Input 1 distribution"},
            {"X1P1", "X1 Param1 (mean/min)", OptionKind::Double, 10.0, 0.0, 0.0, false, {}, ""},
            {"X1P2", "X1 Param2 (sd/max/mode)", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, ""},
            {"X1P3", "X1 Param3 (tri max)", OptionKind::Double, 12.0, 0.0, 0.0, false, {}, ""},
            {"X1Weight", "X1 Weight", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, ""},
            {"X2Dist", "X2 Distribution", OptionKind::Enum, "Normal", 0.0, 0.0, false,
             {"Normal", "Uniform", "Triangular"}, "Input 2 distribution"},
            {"X2P1", "X2 Param1 (mean/min)", OptionKind::Double, 5.0, 0.0, 0.0, false, {}, ""},
            {"X2P2", "X2 Param2 (sd/max/mode)", OptionKind::Double, 0.5, 0.0, 0.0, false, {}, ""},
            {"X2P3", "X2 Param3 (tri max)", OptionKind::Double, 6.0, 0.0, 0.0, false, {}, ""},
            {"X2Weight", "X2 Weight", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, ""},
            {"Inputs", "Inputs (JSON, scripts only)", OptionKind::String, nullptr, 0.0, 0.0, false, {},
             "Array of objects with name, dist, p1, p2, p3, weight; replaces X1 and X2 and allows more inputs"},
            {"LowerSpec", "Lower Spec Limit (LSL)", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Empty = no lower limit"},
            {"UpperSpec", "Upper Spec Limit (USL)", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Empty = no upper limit"},
            {"CheckSpecs", "Compute Spec Exceedance", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Output Distribution Summary", OutputKind::Table, true, {}},
            {"sensitivity", "Input Sensitivity (Correlations)", OutputKind::Table, true, {}},
            {"histogram", "Simulated Output Histogram", OutputKind::Plot, true, {}},
            {"tornado_plot", "Sensitivity Tornado Chart", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"output", "Simulated Output Y", "MC_Y", "Propagated simulation output"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        struct InputDef {
            std::string name;
            std::string dist;
            double p1;
            double p2;
            double p3;
            double weight;
        };

        std::vector<InputDef> defs;
        nlohmann::json inputs = req.options.contains("Inputs") ? req.options["Inputs"] : nlohmann::json();
        if (inputs.is_string()) {
            inputs = nlohmann::json::parse(inputs.get<std::string>(), nullptr, false);
            if (!inputs.is_array()) return invalid_arg("Inputs must be a JSON array of objects");
        }
        if (inputs.is_array() && !inputs.empty()) {
            int idx = 1;
            for (const auto& item : inputs) {
                InputDef d;
                if (!item.is_object()) return invalid_arg("Inputs must be a JSON array of objects");
                d.name = item.value("name", "X" + std::to_string(idx++));
                d.dist = to_lower_copy(item.value("dist", "Normal"));
                d.p1 = item.value("p1", 0.0);
                d.p2 = item.value("p2", 1.0);
                d.p3 = item.value("p3", d.p1 + 2.0);
                d.weight = item.value("weight", 1.0);
                defs.push_back(std::move(d));
            }
        } else {
            defs.push_back({"X1", to_lower_copy(req.option_str("X1Dist", "Normal")),
                            req.option_double("X1P1", 10.0), req.option_double("X1P2", 1.0),
                            req.option_double("X1P3", 12.0), req.option_double("X1Weight", 1.0)});
            defs.push_back({"X2", to_lower_copy(req.option_str("X2Dist", "Normal")),
                            req.option_double("X2P1", 5.0), req.option_double("X2P2", 0.5),
                            req.option_double("X2P3", 6.0), req.option_double("X2Weight", 1.0)});
        }

        const std::string model = to_lower_copy(req.option_str("Model", "LinearSum"));
        const int n_int = req.option_int("N", 2000);
        if (n_int < 10 || n_int > 500000) return invalid_arg("The number of simulations must be from 10 to 500000");
        for (const auto& d : defs) {
            std::string problem;
            if (d.dist == "normal") {
                if (!(d.p2 >= 0.0)) problem = "the standard deviation cannot be negative";
            } else if (d.dist == "uniform") {
                if (!(d.p1 < d.p2)) problem = "the minimum must be below the maximum";
            } else if (d.dist == "triangular") {
                if (!(d.p1 <= d.p2 && d.p2 <= d.p3 && d.p1 < d.p3)) problem = "minimum <= mode <= maximum is required";
            } else {
                problem = "unknown distribution '" + d.dist + "'";
            }
            if (!problem.empty()) return invalid_arg(d.name + ": " + problem);
        }
        if ((model == "quotient" || model == "difference") && defs.size() != 2) return invalid_arg("This model needs exactly two inputs");
        const auto n = static_cast<size_t>(n_int);
        const uint64_t seed = static_cast<uint64_t>(std::max(0, req.option_int("Seed", 42)));
        st::math::StatRng rng(seed);

        const size_t k = defs.size();
        std::vector<std::vector<double>> xs(k, std::vector<double>(n, 0.0));
        for (size_t j = 0; j < k; ++j) {
            for (size_t i = 0; i < n; ++i) {
                if (i % 65536 == 0) job.throw_if_cancelled();
                if (defs[j].dist == "uniform") {
                    xs[j][i] = rng.uniform(defs[j].p1, defs[j].p2);
                } else if (defs[j].dist == "triangular") {
                    xs[j][i] = sample_triangular(rng, defs[j].p1, defs[j].p2, defs[j].p3);
                } else {
                    xs[j][i] = rng.normal(defs[j].p1, std::max(defs[j].p2, 0.0));
                }
            }
        }

        std::vector<double> y(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            if (model == "product") {
                double prod = 1.0;
                for (size_t j = 0; j < k; ++j) prod *= defs[j].weight * xs[j][i];
                y[i] = prod;
            } else if (model == "quotient" && k >= 2) {
                const double den = defs[1].weight * xs[1][i];
                y[i] = (std::abs(den) > 1e-12) ? ((defs[0].weight * xs[0][i]) / den) : kNaN;
            } else if (model == "euclidean") {
                double ss = 0.0;
                for (size_t j = 0; j < k; ++j) {
                    const double v = defs[j].weight * xs[j][i];
                    ss += v * v;
                }
                y[i] = std::sqrt(ss);
            } else if (model == "difference" && k >= 2) {
                y[i] = defs[0].weight * xs[0][i] - defs[1].weight * xs[1][i];
            } else {
                double s = 0.0;
                for (size_t j = 0; j < k; ++j) s += defs[j].weight * xs[j][i];
                y[i] = s;
            }
        }

        const auto stats = st::math::compute_summary_stats(y);
        const auto sorted = st::math::clean_and_sort(y);
        const bool check_specs = req.option_bool("CheckSpecs", false);
        const double lsl = req.option_double("LowerSpec", kNaN);
        const double usl = req.option_double("UpperSpec", kNaN);
        if (check_specs && std::isnan(lsl) && std::isnan(usl)) return invalid_arg("Enter a lower or an upper spec limit");
        if (check_specs && lsl >= usl) return invalid_arg("The lower spec limit must be below the upper one");
        size_t n_below = 0, n_above = 0;
        if (check_specs && !sorted.empty()) {
            for (double v : sorted) {
                if (v < lsl) ++n_below;
                if (v > usl) ++n_above;
            }
        }
        const double p_oos = (check_specs && !sorted.empty())
            ? (static_cast<double>(n_below + n_above) / static_cast<double>(sorted.size()))
            : kNaN;

        ProcedureOutput out;
        if (sorted.size() < n) {
            out.warnings.push_back(std::to_string(n - sorted.size()) + " trial(s) divided by zero and were left out.");
        }
        out.procedure_id = "MC_GENERAL";
        out.title = "Monte Carlo Propagation (" + model + ", N=" + std::to_string(n) + ")";
        out.scalars["mean"] = stats.mean;
        out.scalars["stddev"] = stats.stddev;
        out.scalars["median"] = stats.median;
        out.scalars["p5"] = sorted.empty() ? kNaN : st::math::percentile_sorted(sorted, 5.0);
        out.scalars["p95"] = sorted.empty() ? kNaN : st::math::percentile_sorted(sorted, 95.0);
        out.scalars["prob_oos"] = p_oos;
        out.analysis_summary = "Monte Carlo " + model + " (N=" + std::to_string(n) +
            "): mean = " + fmt_num(stats.mean) + ", SD = " + fmt_num(stats.stddev) +
            ", 90% interval = [" + fmt_num(out.scalars["p5"]) + ", " + fmt_num(out.scalars["p95"]) + "].";

        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Simulated Output Summary";
            t.headers = {"Metric", "Value"};
            t.rows = {
                {cell_str("Model"), cell_str(model)},
                {cell_str("Valid Trials"), cell_int(static_cast<int64_t>(stats.count))},
                {cell_str("Mean"), cell_num(stats.mean)},
                {cell_str("Std. Deviation"), cell_num(stats.stddev)},
                {cell_str("P5"), cell_num(out.scalars["p5"])},
                {cell_str("Median (P50)"), cell_num(stats.median)},
                {cell_str("P95"), cell_num(out.scalars["p95"])},
                {cell_str("Min"), cell_num(stats.minimum)},
                {cell_str("Max"), cell_num(stats.maximum)}
            };
            if (check_specs) {
                if (!std::isnan(lsl)) t.rows.push_back({cell_str("P(Y < LSL)"), cell_num(static_cast<double>(n_below) / static_cast<double>(std::max<size_t>(1, sorted.size())))});
                if (!std::isnan(usl)) {
                    t.rows.push_back({cell_str("P(Y > USL)"), cell_num(static_cast<double>(n_above) / static_cast<double>(std::max<size_t>(1, sorted.size())))});
                }
                t.rows.push_back({cell_str("Total P(Out of Spec)"), cell_num(p_oos)});
            }
            out.tables.push_back(std::move(t));
        }

        std::vector<std::string> snames;
        std::vector<double> scorr;
        if (req.output_enabled("sensitivity") || req.output_enabled("tornado_plot")) {
            TableOutput stbl;
            stbl.key = "sensitivity";
            stbl.title = "Input Sensitivity (Pearson & Spearman Correlation with Y)";
            stbl.headers = {"Input", "Distribution", "Pearson r", "Spearman rho"};
            for (size_t j = 0; j < k; ++j) {
                const double r = st::math::correlation_pearson(xs[j], y);
                const double rho = st::math::spearman_rho(xs[j], y);
                snames.push_back(defs[j].name);
                scorr.push_back(r);
                stbl.rows.push_back({cell_str(defs[j].name), cell_str(defs[j].dist), cell_num(r), cell_num(rho)});
            }
            if (req.output_enabled("sensitivity")) out.tables.push_back(std::move(stbl));
        }

        if (req.output_enabled("histogram")) {
            const auto h = st::math::compute_histogram(y);
            PlotSpec p;
            p.key = "histogram";
            p.title = "Simulated Output Distribution";
            p.kind = PlotKind::Histogram;
            p.x_label = "Y";
            p.y_label = "Frequency";
            PlotSeries s;
            s.name = "Count";
            s.kind = PlotKind::Histogram;
            s.x = h.midpoints;
            for (size_t c : h.counts) s.y.push_back(static_cast<double>(c));
            s.color = "#2563EB";
            p.series.push_back(std::move(s));
            if (check_specs) {
                if (!std::isnan(lsl)) p.ref_lines.push_back({false, lsl, "LSL", "#DC2626", "dash"});
                if (!std::isnan(usl)) p.ref_lines.push_back({false, usl, "USL", "#DC2626", "dash"});
            }
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("tornado_plot") && !snames.empty()) {
            PlotSpec p;
            p.key = "tornado_plot";
            p.title = "Sensitivity Tornado Chart (Pearson r)";
            p.kind = PlotKind::Bar;
            p.x_label = "Input";
            p.y_label = "Correlation with Y";
            PlotSeries s;
            s.name = "Correlation";
            s.kind = PlotKind::Bar;
            s.x = index_seq(snames.size());
            s.y = scorr;
            s.labels = snames;
            s.color = "#16A34A";
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({true, 0.0, "", "#334155", "solid"});
            out.plots.push_back(std::move(p));
        }

        out.saveable_columns.push_back({"output", st::model::Column::make_numeric("MC_Y", y, model)});
        return out;
    }
};

// -----------------------------------------------------------------------------
// 18. MC_ARIMA — Monte Carlo Simulation of AR(p)/ARIMA Paths with Fan Chart
// -----------------------------------------------------------------------------
class McArimaProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MC_ARIMA",
            "Monte Carlo Simulation (ARIMA Time Series Models)",
            "Tools/Monte Carlo/ARIMA Time Series Models",
            "Tools",
            "Simulates multiple future sample paths of an AR(p)/ARIMA(p,d,0) process "
            "using StatRng and summarizes fan-chart quantiles across the forecast horizon.",
            "Monte Carlo Simulation (ARIMA Time Series Models).md",
            {"monte-carlo", "arima", "simulation", "fan-chart", "paths"},
            {"SIM_ARIMA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Initial Series (optional)", InputKind::NumericColumn, false, "Optional historical series used to fit AR(p)"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"ARCoeffs", "AR Coefficients (comma list)", OptionKind::String, "0.7", 0.0, 0.0, false, {},
             "AR coefficients phi_1..phi_p (ignored if Data column provided)"},
            {"Constant", "Constant / Intercept", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, ""},
            {"Sigma", "Innovation Std. Dev.", OptionKind::Double, 1.0, 1e-6, 1e9, true, {}, ""},
            {"DiffOrder", "Integration Order (d)", OptionKind::Int, 0, 0.0, 2.0, true, {},
             "Number of cumulative integrations applied to simulated AR series"},
            {"AROrder", "AR Order (when fitting Data)", OptionKind::Int, 1, 1.0, 12.0, true, {}, ""},
            {"Horizon", "Forecast Horizon", OptionKind::Int, 20, 1.0, 500.0, true, {}, ""},
            {"Paths", "Number of Simulated Paths", OptionKind::Int, 500, 10.0, 50000.0, true, {}, ""},
            {"Seed", "Random Seed", OptionKind::Int, 42, 0.0, 2147483647.0, true, {}, ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"quantiles", "Fan-Chart Path Quantiles", OutputKind::Table, true, {}},
            {"fan_plot", "Simulated AR/ARIMA Fan Chart", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"mean_path", "Mean Simulated Path", "SIM_MEAN", "Average across simulated paths"},
            {"terminal", "Terminal Horizon Values", "SIM_TERM", "Distribution of final-step values"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const int horizon = req.option_int("Horizon", 20);
        const int n_paths = req.option_int("Paths", 500);
        const int d_ord = req.option_int("DiffOrder", 0);
        if (horizon < 1 || horizon > 500 || n_paths < 10 || n_paths > 50000 || d_ord < 0 || d_ord > 2) {
            return invalid_arg("Horizon must be 1 to 500, paths 10 to 50000 and the integration order 0 to 2");
        }
        const uint64_t seed = static_cast<uint64_t>(std::max(0, req.option_int("Seed", 42)));

        const auto phi_res = parse_numbers(req.option_str("ARCoeffs", "0.7"), "AR Coefficients");
        if (!phi_res) return phi_res.error();
        std::vector<double> phi = *phi_res;
        double intercept = req.option_double("Constant", 0.0);
        double sigma = req.option_double("Sigma", 1.0);
        if (!(sigma >= 0.0)) return invalid_arg("The innovation standard deviation cannot be negative");
        std::vector<double> seed_hist;
        std::vector<std::string> warnings;
        // State of the integrated series before the first simulated step
        double last_obs = 0.0, last_slope = 0.0;

        if (!req.input_str("Data").empty()) {
            const auto hist_res = extract_series(databook, req, "Data");
            if (!hist_res) return hist_res.error();
            const auto& hist = hist_res->values;
            warnings = hist_res->warnings;
            const int p_fit = req.option_int("AROrder", 1);
            const std::vector<double> work = st::math::difference(hist, d_ord, 0);
            if (p_fit < 1 || work.size() < static_cast<size_t>(p_fit) + 3) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "The data column has " + std::to_string(hist.size()) + " values; at least " +
                                                std::to_string(p_fit + 3 + d_ord) + " are needed to fit this model");
            }
            const auto [mn, mx] = std::minmax_element(work.begin(), work.end());
            const double size = std::max(std::abs(*mn), std::abs(*mx));
            if (*mx - *mn <= 1e-12 * size) {
                phi = {0.0};
                intercept = *mn;
                sigma = 0.0;
                warnings.push_back(std::string("The data are constant") + (d_ord > 0 ? " after differencing" : "") +
                                   ", so there is no random variation to simulate: all paths are equal.");
            } else {
                const auto fit = st::math::fit_ar(work, p_fit, 1, 0.95, true);
                if (!fit) return fit.error();
                phi = fit->phi;
                intercept = fit->intercept;
                sigma = std::sqrt(fit->sigma2);
            }
            seed_hist.assign(work.end() - static_cast<std::ptrdiff_t>(phi.size()), work.end());
            last_obs = hist.back();
            if (d_ord == 2) last_slope = hist.back() - hist[hist.size() - 2];
        }
        if (phi.empty()) return invalid_arg("Enter at least one AR coefficient");
        const size_t p = phi.size();

        // Stationary when every eigenvalue of the companion matrix lies inside the unit circle
        Eigen::MatrixXd companion = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(p));
        for (size_t j = 0; j < p; ++j) companion(0, static_cast<Eigen::Index>(j)) = phi[j];
        for (Eigen::Index j = 1; j < companion.rows(); ++j) companion(j, j - 1) = 1.0;
        const bool stationary = companion.eigenvalues().cwiseAbs().maxCoeff() < 1.0 - 1e-9;
        if (!stationary) {
            warnings.push_back("The AR coefficients describe a non-stationary process: the simulated paths have no fixed mean level and spread without limit.");
        }
        if (seed_hist.empty()) {
            // Without data the paths start at the process mean, or at 0 when there is none
            seed_hist.assign(p, stationary ? intercept / (1.0 - std::accumulate(phi.begin(), phi.end(), 0.0)) : 0.0);
        }

        // Simulate paths: store values per step for quantile calculation
        st::math::StatRng rng(seed);
        std::vector<std::vector<double>> by_step(static_cast<size_t>(horizon));
        for (auto& v : by_step) v.reserve(static_cast<size_t>(n_paths));
        std::vector<double> terminal(static_cast<size_t>(n_paths), 0.0);

        for (int s = 0; s < n_paths; ++s) {
            if (s % 256 == 0) job.throw_if_cancelled();
            std::vector<double> buf = seed_hist;
            double level = last_obs;
            double slope = last_slope;
            for (int h = 0; h < horizon; ++h) {
                double val = intercept + rng.normal(0.0, sigma);
                for (size_t j = 0; j < p; ++j) {
                    val += phi[j] * buf[buf.size() - 1 - j];
                }
                buf.push_back(val);
                double out_v = val;
                if (d_ord == 1) {
                    level += val;
                    out_v = level;
                } else if (d_ord == 2) {
                    slope += val;
                    level += slope;
                    out_v = level;
                }
                by_step[static_cast<size_t>(h)].push_back(out_v);
                if (h + 1 == horizon) terminal[static_cast<size_t>(s)] = out_v;
            }
        }

        std::vector<double> steps = index_seq(static_cast<size_t>(horizon));
        std::vector<double> q05(static_cast<size_t>(horizon)), q25(static_cast<size_t>(horizon)),
                            q50(static_cast<size_t>(horizon)), q75(static_cast<size_t>(horizon)),
                            q95(static_cast<size_t>(horizon)), means(static_cast<size_t>(horizon));

        TableOutput qtbl;
        qtbl.key = "quantiles";
        qtbl.title = "Simulated Path Quantiles (" + std::to_string(n_paths) + " paths)";
        qtbl.headers = {"Step", "Mean", "P5", "P25", "Median (P50)", "P75", "P95"};
        for (size_t h = 0; h < static_cast<size_t>(horizon); ++h) {
            auto& v = by_step[h];
            std::sort(v.begin(), v.end());
            means[h] = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
            q05[h] = st::math::percentile_sorted(v, 5.0);
            q25[h] = st::math::percentile_sorted(v, 25.0);
            q50[h] = st::math::percentile_sorted(v, 50.0);
            q75[h] = st::math::percentile_sorted(v, 75.0);
            q95[h] = st::math::percentile_sorted(v, 95.0);
            qtbl.rows.push_back({
                cell_int(static_cast<int64_t>(h + 1)), cell_num(means[h]),
                cell_num(q05[h]), cell_num(q25[h]), cell_num(q50[h]), cell_num(q75[h]), cell_num(q95[h])
            });
        }

        ProcedureOutput out;
        out.warnings = warnings;
        out.procedure_id = "MC_ARIMA";
        out.title = "Monte Carlo ARIMA(" + std::to_string(p) + "," + std::to_string(d_ord) + ",0) Simulation";
        out.scalars["horizon"] = static_cast<double>(horizon);
        out.scalars["n_paths"] = static_cast<double>(n_paths);
        out.scalars["final_mean"] = means.back();
        out.scalars["final_p5"] = q05.back();
        out.scalars["final_p95"] = q95.back();
        out.scalars["sigma"] = sigma;
        out.analysis_summary = "Simulated " + std::to_string(n_paths) + " ARIMA(" +
            std::to_string(p) + "," + std::to_string(d_ord) + ",0) paths over " +
            std::to_string(horizon) + " steps: terminal mean = " + fmt_num(means.back()) +
            ", 90% fan = [" + fmt_num(q05.back()) + ", " + fmt_num(q95.back()) + "].";

        if (req.output_enabled("quantiles")) out.tables.push_back(std::move(qtbl));
        if (req.output_enabled("fan_plot")) {
            PlotSpec ps;
            ps.key = "fan_plot";
            ps.title = "ARIMA Simulation Fan Chart (P5-P95 & P25-P75)";
            ps.kind = PlotKind::Line;
            ps.x_label = "Horizon Step";
            ps.y_label = "Simulated Value";
            PlotSeries s_outer{"90% Band (P5-P95)", PlotKind::Line, steps, q50};
            s_outer.lower = q05; s_outer.upper = q95;
            s_outer.show_line = true; s_outer.show_markers = false; s_outer.color = "#2563EB";
            PlotSeries s_inner{"50% Band (P25-P75)", PlotKind::Line, steps, means};
            s_inner.lower = q25; s_inner.upper = q75;
            s_inner.show_line = true; s_inner.show_markers = false; s_inner.line_style = "dash"; s_inner.color = "#DC2626";
            ps.series.push_back(std::move(s_outer));
            ps.series.push_back(std::move(s_inner));
            out.plots.push_back(std::move(ps));
        }

        out.saveable_columns.push_back({"mean_path", st::model::Column::make_numeric("SIM_MEAN", means)});
        out.saveable_columns.push_back({"terminal", st::model::Column::make_numeric("SIM_TERM", terminal)});
        return out;
    }
};

// -----------------------------------------------------------------------------
// 19. MVNORM_RNG — Multivariate Normal Random Number Generation
// -----------------------------------------------------------------------------
class MvNormRngProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MVNORM_RNG",
            "Multivariate Normal Random Numbers",
            "Tools/Monte Carlo/Multivariate Normal Random Numbers",
            "Tools",
            "Generates multivariate normal samples using Eigen LLT/LDLT Cholesky decomposition "
            "via StatRng::multivariate_normal, with sample vs. target mean/covariance diagnostics.",
            "Multivariate Normal Random Numbers.md",
            {"multivariate", "normal", "rng", "cholesky", "covariance", "simulation"},
            {"MVN_RNG"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Columns", "Source Columns (optional, to match mean/cov)", InputKind::NumericColumnList, false,
             "Optional numeric columns from which to estimate target mean & covariance"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"N", "Sample Size", OptionKind::Int, 1000, 10.0, 200000.0, true, {}, ""},
            {"Means", "Target Means (comma list)", OptionKind::String, "0,0", 0.0, 0.0, false, {}, ""},
            {"Covariance", "Target Covariance (row-major comma list)", OptionKind::String, "1,0.5,0.5,1", 0.0, 0.0, false, {}, ""},
            {"Seed", "Random Seed", OptionKind::Int, 42, 0.0, 2147483647.0, true, {}, ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"comparison", "Target vs. Sample Mean & Covariance", OutputKind::Table, true, {}},
            {"scatter_plot", "Scatter Plot (Dim 1 vs. Dim 2)", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"MVN_1", "Simulated Variable 1", "MVN_1", "One column per variable; named SIM_... when source columns are given"},
            {"MVN_2", "Simulated Variable 2", "MVN_2", ""}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const int n = req.option_int("N", 1000);
        if (n < 10 || n > 200000) return invalid_arg("Sample size must be from 10 to 200000");
        const uint64_t seed = static_cast<uint64_t>(std::max(0, req.option_int("Seed", 42)));

        Eigen::VectorXd target_mean;
        Eigen::MatrixXd target_cov;
        std::vector<std::string> dim_names;

        const auto src_names = req.input_list("Columns");
        if (!src_names.empty()) {
            std::vector<const st::model::Column*> cols;
            for (const auto& sn : src_names) {
                const auto* c = databook.resolve_column(sn);
                if (!c) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + sn);
                cols.push_back(c);
                dim_names.push_back("SIM_" + c->name);
            }
            std::vector<std::vector<double>> aligned;
            if (!extract_aligned_columns(cols, req, aligned) || aligned[0].size() < 2) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "At least 2 complete rows required to estimate covariance");
            }
            const auto d = static_cast<Eigen::Index>(cols.size());
            const auto nr = static_cast<Eigen::Index>(aligned[0].size());
            Eigen::MatrixXd M(nr, d);
            for (Eigen::Index j = 0; j < d; ++j) {
                for (Eigen::Index i = 0; i < nr; ++i) {
                    M(i, j) = aligned[static_cast<size_t>(j)][static_cast<size_t>(i)];
                }
            }
            target_mean = M.colwise().mean().transpose();
            target_cov = st::math::covariance_matrix(M);
        } else {
            const auto mu_res = parse_numbers(req.option_str("Means", "0,0"), "Target Means");
            if (!mu_res) return mu_res.error();
            const auto cov_res = parse_numbers(req.option_str("Covariance", "1,0.5,0.5,1"), "Target Covariance");
            if (!cov_res) return cov_res.error();
            const auto &mu_vec = *mu_res, &cov_vec = *cov_res;
            const size_t d = mu_vec.size();
            if (d < 1 || cov_vec.size() != d * d) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Covariance must have d*d entries matching Means length d");
            }
            target_mean.resize(static_cast<Eigen::Index>(d));
            target_cov.resize(static_cast<Eigen::Index>(d), static_cast<Eigen::Index>(d));
            for (size_t i = 0; i < d; ++i) {
                target_mean(static_cast<Eigen::Index>(i)) = mu_vec[i];
                dim_names.push_back("MVN_" + std::to_string(i + 1));
                for (size_t j = 0; j < d; ++j) {
                    target_cov(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = cov_vec[i * d + j];
                }
            }
        }

        // A covariance matrix must be symmetric with no negative eigenvalue
        const Eigen::VectorXd sds = target_cov.diagonal().cwiseMax(0.0).cwiseSqrt();
        for (Eigen::Index i = 0; i < target_cov.rows(); ++i) {
            if (target_cov(i, i) < 0.0) return invalid_arg("The variance of variable " + std::to_string(i + 1) + " is negative");
            for (Eigen::Index j = 0; j < i; ++j) {
                if (std::abs(target_cov(i, j) - target_cov(j, i)) > 1e-9 * sds(i) * sds(j) + 1e-300) {
                    return invalid_arg("The covariance matrix is not symmetric: entries (" + std::to_string(j + 1) + "," + std::to_string(i + 1) +
                                       ") = " + fmt_num(target_cov(j, i), 6) + " and (" + std::to_string(i + 1) + "," + std::to_string(j + 1) +
                                       ") = " + fmt_num(target_cov(i, j), 6) + " differ");
                }
            }
        }
        const Eigen::VectorXd eig = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(target_cov, Eigen::EigenvaluesOnly).eigenvalues();
        if (eig.minCoeff() < -1e-10 * std::max(eig.maxCoeff(), 0.0)) {
            return invalid_arg("The covariance matrix is not positive semi-definite (smallest eigenvalue " + fmt_num(eig.minCoeff(), 4) +
                               "); no distribution has these covariances");
        }

        const Eigen::Index d = target_mean.size();
        st::math::StatRng rng(seed);
        const Eigen::MatrixXd samples = rng.multivariate_normal(target_mean, target_cov, n);
        const Eigen::VectorXd sample_mean = samples.colwise().mean().transpose();
        const Eigen::MatrixXd sample_cov = st::math::covariance_matrix(samples);

        const double max_mean_err = (sample_mean - target_mean).cwiseAbs().maxCoeff();
        const double max_cov_err = (sample_cov - target_cov).cwiseAbs().maxCoeff();

        ProcedureOutput out;
        out.procedure_id = "MVNORM_RNG";
        out.title = "Multivariate Normal Random Numbers (d=" + std::to_string(d) + ", n=" + std::to_string(n) + ")";
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["d"] = static_cast<double>(d);
        out.scalars["max_mean_err"] = max_mean_err;
        out.scalars["max_cov_err"] = max_cov_err;
        out.scalars["sample_mean_1"] = sample_mean(0);
        out.scalars["sample_var_1"] = sample_cov(0, 0);
        if (d >= 2) {
            out.scalars["sample_cov_12"] = sample_cov(0, 1);
            out.scalars["sample_corr_12"] = sample_cov(0, 1) / std::sqrt(std::max(1e-18, sample_cov(0, 0) * sample_cov(1, 1)));
        }
        out.analysis_summary = "Generated " + std::to_string(n) + " " + std::to_string(d) +
            "D MVN samples: max |mean error| = " + fmt_num(max_mean_err) +
            ", max |cov error| = " + fmt_num(max_cov_err) + ".";

        if (req.output_enabled("comparison")) {
            TableOutput t;
            t.key = "comparison";
            t.title = "Target vs. Sample Mean & Covariance";
            t.headers = {"Quantity", "Target", "Sample", "Difference"};
            for (Eigen::Index i = 0; i < d; ++i) {
                t.rows.push_back({
                    cell_str("Mean[" + dim_names[static_cast<size_t>(i)] + "]"),
                    cell_num(target_mean(i)),
                    cell_num(sample_mean(i)),
                    cell_num(sample_mean(i) - target_mean(i))
                });
            }
            for (Eigen::Index i = 0; i < d; ++i) {
                for (Eigen::Index j = i; j < d; ++j) {
                    t.rows.push_back({
                        cell_str("Cov[" + std::to_string(i + 1) + "," + std::to_string(j + 1) + "]"),
                        cell_num(target_cov(i, j)),
                        cell_num(sample_cov(i, j)),
                        cell_num(sample_cov(i, j) - target_cov(i, j))
                    });
                }
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("scatter_plot") && d >= 2) {
            const Eigen::Index plot_n = std::min<Eigen::Index>(n, 2000);
            std::vector<double> sx(static_cast<size_t>(plot_n)), sy(static_cast<size_t>(plot_n));
            for (Eigen::Index i = 0; i < plot_n; ++i) {
                sx[static_cast<size_t>(i)] = samples(i, 0);
                sy[static_cast<size_t>(i)] = samples(i, 1);
            }
            PlotSpec p;
            p.key = "scatter_plot";
            p.title = dim_names[0] + " vs. " + dim_names[1];
            p.kind = PlotKind::Scatter;
            p.x_label = dim_names[0];
            p.y_label = dim_names[1];
            PlotSeries s{"Simulated", PlotKind::Scatter, sx, sy};
            s.show_markers = true; s.show_line = false; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        for (Eigen::Index j = 0; j < d; ++j) {
            std::vector<double> col_vals(static_cast<size_t>(n));
            for (Eigen::Index i = 0; i < n; ++i) col_vals[static_cast<size_t>(i)] = samples(i, j);
            out.saveable_columns.push_back({
                dim_names[static_cast<size_t>(j)],
                st::model::Column::make_numeric(dim_names[static_cast<size_t>(j)], std::move(col_vals))
            });
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// 20. KRIGING — 2D Ordinary Kriging
// -----------------------------------------------------------------------------
struct VariogramParams {
    std::string model{"spherical"};  // "spherical", "exponential", "gaussian"
    double nugget{0.0};
    double sill{1.0};   // total sill (>= nugget)
    double range{1.0};  // positive range
};

// Correlation-type part of the variogram models: 0 at h = 0, 1 (or close to it) at h = range
double variogram_shape(const std::string& model, double hr) {
    if (model == "exponential") return -std::expm1(-3.0 * hr);
    if (model == "gaussian") return -std::expm1(-3.0 * hr * hr);
    return hr >= 1.0 ? 1.0 : 1.5 * hr - 0.5 * hr * hr * hr;
}

struct VariogramLag {
    double h{0.0};       // mean distance of the pairs
    double gamma{0.0};   // half the mean squared difference
    double pairs{0.0};
};

// Sample variogram in 15 classes up to half the largest distance. Beyond 2000 points an evenly
// spaced subset is used, since the number of pairs grows with the square.
std::vector<VariogramLag> sample_variogram(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z,
                                           double max_lag, const st::core::JobContext& job) {
    constexpr size_t kLags = 15;
    std::vector<VariogramLag> lags(kLags);
    const size_t step = (x.size() + 1999) / 2000;
    for (size_t i = 0; i < x.size(); i += step) {
        job.throw_if_cancelled();
        for (size_t j = i + step; j < x.size(); j += step) {
            const double h = std::hypot(x[i] - x[j], y[i] - y[j]);
            if (h > max_lag) continue;
            auto& lag = lags[std::min(kLags - 1, static_cast<size_t>(h / max_lag * static_cast<double>(kLags)))];
            lag.h += h;
            lag.gamma += 0.5 * (z[i] - z[j]) * (z[i] - z[j]);
            lag.pairs += 1.0;
        }
    }
    std::erase_if(lags, [](const VariogramLag& l) { return l.pairs == 0.0; });
    for (auto& l : lags) {
        l.h /= l.pairs;
        l.gamma /= l.pairs;
    }
    return lags;
}

// Weighted least squares fit of the partial sill and range for a given nugget, in two rounds:
// weights = pairs, then pairs / fitted^2. A positive `sill` or `range` is kept fixed.
bool fit_variogram(const std::vector<VariogramLag>& lags, const std::string& model, double nugget, double& sill, double& range,
                   double max_lag) {
    const bool fix_sill = sill > 0.0, fix_range = range > 0.0;
    if (lags.size() < 3) return false;
    std::vector<double> w;
    for (const auto& l : lags) w.push_back(l.pairs);
    double c = 0.0, a = range;
    for (int round = 0; round < 2; ++round) {
        const auto partial_sill = [&](double r) {
            if (fix_sill) return sill - nugget;
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < lags.size(); ++i) {
                const double f = variogram_shape(model, lags[i].h / r);
                num += w[i] * f * (lags[i].gamma - nugget);
                den += w[i] * f * f;
            }
            return den > 0.0 ? std::max(0.0, num / den) : 0.0;
        };
        const auto sse = [&](double r) {
            const double ps = partial_sill(r);
            double s = 0.0;
            for (size_t i = 0; i < lags.size(); ++i) {
                s += w[i] * std::pow(lags[i].gamma - nugget - ps * variogram_shape(model, lags[i].h / r), 2);
            }
            return s;
        };
        if (!fix_range) {
            // The sum of squares can have several minima: scan, then refine around the best range
            const double lo = 0.5 * lags.front().h, hi = 3.0 * max_lag;
            constexpr int kScan = 60;
            const double ratio = std::pow(hi / lo, 1.0 / kScan);
            double best = std::numeric_limits<double>::infinity();
            for (int i = 0; i <= kScan; ++i) {
                const double r = lo * std::pow(ratio, i);
                if (const double s = sse(r); s < best) {
                    best = s;
                    a = r;
                }
            }
            a = st::math::minimize_1d(sse, std::max(lo, a / ratio), std::min(hi, a * ratio), 1e-10 * a, 200).x[0];
        }
        c = partial_sill(a);
        if (!(c > 0.0)) return false;
        for (size_t i = 0; i < lags.size(); ++i) {
            const double g = nugget + c * variogram_shape(model, lags[i].h / a);
            w[i] = lags[i].pairs / (g * g);
        }
    }
    sill = nugget + c;
    range = a;
    return true;
}

// 2D ordinary kriging. Up to kGlobal points one system with all data is solved; larger data sets
// use the kNear nearest points of every target.
struct OrdinaryKrigingEngine {
    static constexpr size_t kGlobal = 1000;
    static constexpr size_t kNear = 48;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    VariogramParams params;
    Eigen::PartialPivLU<Eigen::MatrixXd> lu;  // all-data system

    [[nodiscard]] bool local() const { return x.size() > kGlobal; }

    [[nodiscard]] double covariance(double h) const {
        if (h <= 0.0) return params.sill;
        return (params.sill - params.nugget) * (1.0 - variogram_shape(params.model, h / params.range));
    }

    [[nodiscard]] Eigen::MatrixXd system(const std::vector<size_t>& idx) const {
        const auto m = static_cast<Eigen::Index>(idx.size());
        Eigen::MatrixXd K = Eigen::MatrixXd::Constant(m + 1, m + 1, 1.0);
        for (Eigen::Index i = 0; i < m; ++i) {
            const size_t a = idx[static_cast<size_t>(i)];
            K(i, i) = params.sill * (1.0 + 1e-10);
            for (Eigen::Index j = i + 1; j < m; ++j) {
                const size_t b = idx[static_cast<size_t>(j)];
                K(i, j) = K(j, i) = covariance(std::hypot(x[a] - x[b], y[a] - y[b]));
            }
        }
        K(m, m) = 0.0;
        // The unbiasedness row is scaled with the sill, so the conditioning does not depend on the units of Z
        K.row(m).head(m) *= params.sill;
        K.col(m).head(m) *= params.sill;
        return K;
    }

    void fit() {
        if (local()) return;
        std::vector<size_t> all(x.size());
        std::iota(all.begin(), all.end(), size_t{0});
        lu.compute(system(all));
    }

    [[nodiscard]] std::pair<double, double> solve_at(double px, double py, const std::vector<size_t>& idx,
                                                     const Eigen::PartialPivLU<Eigen::MatrixXd>& sys) const {
        const auto m = static_cast<Eigen::Index>(idx.size());
        Eigen::VectorXd k0(m + 1);
        for (Eigen::Index i = 0; i < m; ++i) {
            k0(i) = covariance(std::hypot(x[idx[static_cast<size_t>(i)]] - px, y[idx[static_cast<size_t>(i)]] - py));
        }
        k0(m) = params.sill;
        const Eigen::VectorXd w = sys.solve(k0);
        double est = 0.0;
        for (Eigen::Index i = 0; i < m; ++i) est += w(i) * z[idx[static_cast<size_t>(i)]];
        return {est, std::max(0.0, params.sill - w.dot(k0))};
    }

    // Prediction and kriging variance; `skip` leaves one data point out.
    [[nodiscard]] std::pair<double, double> predict(double px, double py, size_t skip = static_cast<size_t>(-1)) const {
        std::vector<size_t> idx(x.size());
        std::iota(idx.begin(), idx.end(), size_t{0});
        if (!local()) return solve_at(px, py, idx, lu);
        if (skip < idx.size()) idx.erase(idx.begin() + static_cast<std::ptrdiff_t>(skip));
        const auto dist2 = [&](size_t i) { return (x[i] - px) * (x[i] - px) + (y[i] - py) * (y[i] - py); };
        std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kNear), idx.end(),
                         [&](size_t a, size_t b) { return dist2(a) < dist2(b); });
        idx.resize(kNear);
        return solve_at(px, py, idx, Eigen::PartialPivLU<Eigen::MatrixXd>(system(idx)));
    }

    // Leave-one-out errors: from the inverse of the all-data system (Dubrule), or by direct
    // re-prediction with neighbourhoods. Points beyond the first 5000 evenly spaced ones stay NaN.
    [[nodiscard]] std::vector<double> loocv_errors(const st::core::JobContext& job) const {
        const size_t n = x.size();
        std::vector<double> errs(n, kNaN);
        if (!local()) {
            const auto m = static_cast<Eigen::Index>(n);
            const Eigen::MatrixXd Kinv = lu.inverse();
            Eigen::VectorXd rhs = Eigen::VectorXd::Zero(m + 1);
            for (Eigen::Index i = 0; i < m; ++i) rhs(i) = z[static_cast<size_t>(i)];
            const Eigen::VectorXd alpha = Kinv * rhs;
            for (Eigen::Index i = 0; i < m; ++i) errs[static_cast<size_t>(i)] = alpha(i) / Kinv(i, i);
            return errs;
        }
        for (size_t i = 0; i < n; i += (n + 4999) / 5000) {
            if (i % 64 == 0) job.throw_if_cancelled();
            errs[i] = z[i] - predict(x[i], y[i], i).first;
        }
        return errs;
    }
};

class KrigingProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "KRIGING",
            "Kriging",
            "Tools/Spatial/Kriging",
            "Tools",
            "Performs 2D Ordinary Kriging interpolation with spherical, exponential, or "
            "Gaussian variogram models, leave-one-out cross-validation, and prediction/variance grids.",
            "Kriging.md",
            {"kriging", "geostatistics", "spatial", "variogram", "interpolation", "heatmap"},
            {"ORDINARY_KRIGING"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Coordinate", InputKind::NumericColumn, true, "Easting / X coordinate"},
            {"Y", "Y Coordinate", InputKind::NumericColumn, true, "Northing / Y coordinate"},
            {"Z", "Variable (Z)", InputKind::NumericColumn, true, "Measured variable to interpolate"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Variogram", "Variogram Model", OptionKind::Enum, "Spherical", 0.0, 0.0, false,
             {"Spherical", "Exponential", "Gaussian"}, "Semivariogram covariance model"},
            {"Nugget", "Nugget (C0)", OptionKind::Double, 0.0, 0.0, 1e12, true, {},
             "Nugget effect (0 = exact interpolator)"},
            {"Sill", "Total Sill (C0+C1, 0=auto)", OptionKind::Double, 0.0, 0.0, 1e12, true, {},
             "Total sill (0 = fitted to the sample variogram)"},
            {"Range", "Range (a, 0=auto)", OptionKind::Double, 0.0, 0.0, 1e12, true, {},
             "Range (0 = fitted to the sample variogram)"},
            {"GridX", "Grid Columns (nx)", OptionKind::Int, 25, 5.0, 100.0, true, {}, ""},
            {"GridY", "Grid Rows (ny)", OptionKind::Int, 25, 5.0, 100.0, true, {}, ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Variogram & Cross-Validation Summary", OutputKind::Table, true, {}},
            {"variogram_plot", "Sample & Model Variogram", OutputKind::Plot, true, {}},
            {"prediction_map", "Kriging Prediction Heatmap", OutputKind::Plot, true, {}},
            {"variance_map", "Kriging Variance Heatmap", OutputKind::Plot, true, {}},
            {"cv_plot", "Cross-Validation Scatter", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto xc_res = required_column(databook, req, "X");
        if (!xc_res) return xc_res.error();
        const auto yc_res = required_column(databook, req, "Y");
        if (!yc_res) return yc_res.error();
        const auto zc_res = required_column(databook, req, "Z");
        if (!zc_res) return zc_res.error();
        const auto *xc = *xc_res, *yc = *yc_res, *zc = *zc_res;
        std::vector<std::vector<double>> aligned;
        (void)extract_aligned_columns({xc, yc, zc}, req, aligned);
        std::vector<std::string> warnings;

        // Points at the same location make the system singular: replace them by their mean
        std::map<std::pair<double, double>, std::pair<double, double>> sites;  // location -> sum of z, count
        for (size_t i = 0; i < aligned[0].size(); ++i) {
            auto& site = sites[{aligned[0][i], aligned[1][i]}];
            site.first += aligned[2][i];
            site.second += 1.0;
        }
        if (sites.size() < aligned[0].size()) {
            warnings.push_back(std::to_string(aligned[0].size() - sites.size()) +
                               " point(s) share a location with another one; each such location was replaced by its mean value.");
            aligned.assign(3, {});
            for (const auto& [loc, sum] : sites) {
                aligned[0].push_back(loc.first);
                aligned[1].push_back(loc.second);
                aligned[2].push_back(sum.first / sum.second);
            }
        }
        const size_t n = aligned[0].size();
        if (n < 4) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "KRIGING requires at least 4 complete (X, Y, Z) points at different locations");
        }
        constexpr size_t kMaxPoints = 50000;
        if (n > kMaxPoints) return invalid_arg("KRIGING handles at most " + std::to_string(kMaxPoints) + " points");

        const auto [xmin_it, xmax_it] = std::minmax_element(aligned[0].begin(), aligned[0].end());
        const auto [ymin_it, ymax_it] = std::minmax_element(aligned[1].begin(), aligned[1].end());
        const double xmin = *xmin_it, xmax = *xmax_it;
        const double ymin = *ymin_it, ymax = *ymax_it;
        const double diag = std::hypot(xmax - xmin, ymax - ymin);
        const auto z_stats = st::math::compute_summary_stats(aligned[2]);

        VariogramParams vp;
        vp.model = to_lower_copy(req.option_str("Variogram", "Spherical"));
        vp.nugget = req.option_double("Nugget", 0.0);
        vp.sill = req.option_double("Sill", 0.0);
        vp.range = req.option_double("Range", 0.0);
        if (vp.nugget < 0.0 || vp.sill < 0.0 || vp.range < 0.0) return invalid_arg("Nugget, sill and range cannot be negative");
        if (vp.sill > 0.0 && vp.sill <= vp.nugget) return invalid_arg("The total sill must be larger than the nugget");
        const auto lags = sample_variogram(aligned[0], aligned[1], aligned[2], 0.5 * diag, job);
        const bool automatic = !(vp.sill > 0.0) || !(vp.range > 0.0);
        if (automatic) {
            if (!(z_stats.maximum > z_stats.minimum)) return invalid_arg("Z has the same value everywhere, so no variogram can be fitted");
            if (!fit_variogram(lags, vp.model, vp.nugget, vp.sill, vp.range, 0.5 * diag)) {
                if (!(vp.sill > 0.0)) vp.sill = vp.nugget + z_stats.variance;
                if (!(vp.range > 0.0)) vp.range = 0.5 * diag;
                warnings.push_back("The variogram could not be fitted; the sample variance and half the diagonal of the area were used as sill and range.");
            } else if (!(req.option_double("Range", 0.0) > 0.0) && vp.range > 0.99 * 1.5 * diag) {
                warnings.push_back("The sample variogram does not level off within the area, so the fitted range is only the largest value tried and the sill is uncertain.");
            }
        }

        OrdinaryKrigingEngine engine;
        engine.x = std::move(aligned[0]);
        engine.y = std::move(aligned[1]);
        engine.z = std::move(aligned[2]);
        engine.params = vp;
        engine.fit();
        if (engine.local()) {
            warnings.push_back("With more than " + std::to_string(OrdinaryKrigingEngine::kGlobal) + " points every prediction uses the " +
                               std::to_string(OrdinaryKrigingEngine::kNear) + " nearest points only.");
        }

        // Exactness / LOOCV diagnostics
        const auto cv_err = engine.loocv_errors(job);
        double cv_me = 0.0, cv_mae = 0.0, cv_mse = 0.0, n_cv = 0.0;
        std::vector<double> cv_pred, cv_obs;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(cv_err[i])) continue;
            cv_pred.push_back(engine.z[i] - cv_err[i]);
            cv_obs.push_back(engine.z[i]);
            cv_me += cv_err[i];
            cv_mae += std::abs(cv_err[i]);
            cv_mse += cv_err[i] * cv_err[i];
            n_cv += 1.0;
        }
        cv_me /= n_cv;
        cv_mae /= n_cv;
        cv_mse /= n_cv;
        const double cv_rmse = std::sqrt(cv_mse);

        // Build prediction and kriging variance grids
        const int nx = std::clamp(req.option_int("GridX", 25), 5, 100);
        const int ny = std::clamp(req.option_int("GridY", 25), 5, 100);
        const double dx = std::max(xmax - xmin, 1e-6);
        const double dy = std::max(ymax - ymin, 1e-6);

        std::vector<std::vector<double>> pred_grid(static_cast<size_t>(ny), std::vector<double>(static_cast<size_t>(nx), 0.0));
        std::vector<std::vector<double>> var_grid(static_cast<size_t>(ny), std::vector<double>(static_cast<size_t>(nx), 0.0));
        std::vector<std::string> col_lbl(static_cast<size_t>(nx)), row_lbl(static_cast<size_t>(ny));
        double pred_min = 1e300, pred_max = -1e300, var_max = 0.0;

        for (int ix = 0; ix < nx; ++ix) {
            const double gx = xmin + dx * static_cast<double>(ix) / static_cast<double>(nx - 1);
            col_lbl[static_cast<size_t>(ix)] = fmt_num(gx, 4);
        }
        for (int iy = 0; iy < ny; ++iy) {
            job.throw_if_cancelled();
            const double gy = ymin + dy * static_cast<double>(iy) / static_cast<double>(ny - 1);
            row_lbl[static_cast<size_t>(iy)] = fmt_num(gy, 4);
            for (int ix = 0; ix < nx; ++ix) {
                const double gx = xmin + dx * static_cast<double>(ix) / static_cast<double>(nx - 1);
                const auto [est, v] = engine.predict(gx, gy);
                pred_grid[static_cast<size_t>(iy)][static_cast<size_t>(ix)] = est;
                var_grid[static_cast<size_t>(iy)][static_cast<size_t>(ix)] = v;
                pred_min = std::min(pred_min, est);
                pred_max = std::max(pred_max, est);
                var_max = std::max(var_max, v);
            }
        }

        const auto [mid_est, mid_var] = engine.predict(0.5 * (xmin + xmax), 0.5 * (ymin + ymax));

        ProcedureOutput out;
        out.warnings = warnings;
        out.procedure_id = "KRIGING";
        out.title = "Ordinary Kriging (" + vp.model + ")";
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["nugget"] = vp.nugget;
        out.scalars["sill"] = vp.sill;
        out.scalars["range"] = vp.range;
        out.scalars["cv_me"] = cv_me;
        out.scalars["cv_mae"] = cv_mae;
        out.scalars["cv_rmse"] = cv_rmse;
        out.scalars["pred_min"] = pred_min;
        out.scalars["pred_max"] = pred_max;
        out.scalars["center_pred"] = mid_est;
        out.scalars["center_var"] = mid_var;
        out.scalars["max_var"] = var_max;

        out.analysis_summary = "2D Ordinary Kriging (" + vp.model + ", n=" + std::to_string(n) +
            ", nugget=" + fmt_num(vp.nugget) + ", sill=" + fmt_num(vp.sill) +
            ", range=" + fmt_num(vp.range) + "): LOOCV RMSE = " + fmt_num(cv_rmse) +
            ", MAE = " + fmt_num(cv_mae) + ".";

        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Variogram Model & Cross-Validation Summary";
            t.headers = {"Metric", "Value"};
            t.rows = {
                {cell_str("Variogram Model"), cell_str(vp.model)},
                {cell_str("Sample Points"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Nugget (C0)"), cell_num(vp.nugget)},
                {cell_str("Total Sill (C0+C1)"), cell_num(vp.sill)},
                {cell_str("Range (a)"), cell_num(vp.range)},
                {cell_str("Grid Size"), cell_str(std::to_string(nx) + " x " + std::to_string(ny))},
                {cell_str("LOOCV Mean Error"), cell_num(cv_me)},
                {cell_str("LOOCV MAE"), cell_num(cv_mae)},
                {cell_str("LOOCV RMSE"), cell_num(cv_rmse)},
                {cell_str("Grid Pred Min"), cell_num(pred_min)},
                {cell_str("Grid Pred Max"), cell_num(pred_max)},
                {cell_str("Max Kriging Variance"), cell_num(var_max)}
            };
            if (automatic) t.footnotes.push_back("Sill and range marked 0 were fitted to the sample variogram by weighted least squares (weights: pairs and model).");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("variogram_plot") && !lags.empty()) {
            PlotSpec p;
            p.key = "variogram_plot";
            p.title = "Sample Variogram and Model";
            p.kind = PlotKind::Scatter;
            p.x_label = "Distance";
            p.y_label = "Semivariance";
            PlotSeries pts;
            pts.name = "Sample";
            pts.kind = PlotKind::Scatter;
            for (const auto& l : lags) {
                pts.x.push_back(l.h);
                pts.y.push_back(l.gamma);
            }
            pts.show_markers = true; pts.show_line = false; pts.color = "#2563EB";
            PlotSeries line;
            line.name = "Model (" + vp.model + ")";
            line.kind = PlotKind::Line;
            for (int i = 0; i <= 60; ++i) {
                const double h = 0.5 * diag * static_cast<double>(i) / 60.0;
                line.x.push_back(h);
                line.y.push_back(vp.nugget + (vp.sill - vp.nugget) * variogram_shape(vp.model, h / vp.range));
            }
            line.show_line = true; line.show_markers = false; line.color = "#DC2626";
            p.series.push_back(std::move(pts));
            p.series.push_back(std::move(line));
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("prediction_map")) {
            PlotSpec p;
            p.key = "prediction_map";
            p.title = "Ordinary Kriging Prediction Surface";
            p.kind = PlotKind::Heatmap;
            p.x_label = xc->name;
            p.y_label = yc->name;
            p.z_label = zc->name;
            p.matrix = std::move(pred_grid);
            p.col_labels = col_lbl;
            p.row_labels = row_lbl;
            p.has_x_bounds = true; p.x_min = xmin; p.x_max = xmax;
            p.has_y_bounds = true; p.y_min = ymin; p.y_max = ymax;
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("variance_map")) {
            PlotSpec p;
            p.key = "variance_map";
            p.title = "Ordinary Kriging Estimation Variance";
            p.kind = PlotKind::Heatmap;
            p.x_label = xc->name;
            p.y_label = yc->name;
            p.z_label = "Variance";
            p.matrix = std::move(var_grid);
            p.col_labels = std::move(col_lbl);
            p.row_labels = std::move(row_lbl);
            p.has_x_bounds = true; p.x_min = xmin; p.x_max = xmax;
            p.has_y_bounds = true; p.y_min = ymin; p.y_max = ymax;
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("cv_plot")) {
            PlotSpec p;
            p.key = "cv_plot";
            p.title = "Leave-One-Out Cross-Validation: Observed vs. Predicted";
            p.kind = PlotKind::Scatter;
            p.x_label = "Predicted " + zc->name;
            p.y_label = "Observed " + zc->name;
            PlotSeries s{"LOOCV", PlotKind::Scatter, cv_pred, cv_obs};
            s.show_markers = true; s.show_line = false; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        return out;
    }
};

}  // namespace

void register_forecast_life_sim(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<McRngProcedure>());
    registry.register_procedure(std::make_shared<McGeneralProcedure>());
    registry.register_procedure(std::make_shared<McArimaProcedure>());
    registry.register_procedure(std::make_shared<MvNormRngProcedure>());
    registry.register_procedure(std::make_shared<KrigingProcedure>());
}

}  // namespace st::proc::fl_detail
