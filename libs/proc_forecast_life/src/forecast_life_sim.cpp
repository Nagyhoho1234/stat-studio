// =============================================================================
//  forecast_life_sim.cpp — MC_RNG, MC_GENERAL, MC_ARIMA, MVNORM_RNG, KRIGING
// =============================================================================

#include "forecast_life_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
            {"Param1", "Parameter 1", OptionKind::Double, 0.0, 0.0, 0.0, false, {},
             "Mean / min / rate / shape / alpha / df / lambda / n / p"},
            {"Param2", "Parameter 2", OptionKind::Double, 1.0, 0.0, 0.0, false, {},
             "SD / max / scale / beta / df2 / mode / p"},
            {"Param3", "Parameter 3 (Triangular max)", OptionKind::Double, 2.0, 0.0, 0.0, false, {},
             "Upper bound for Triangular distribution"},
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
        const int n_int = std::clamp(req.option_int("N", 1000), 1, 1000000);
        const auto n = static_cast<size_t>(n_int);
        const double p1 = req.option_double("Param1", 0.0);
        const double p2 = req.option_double("Param2", 1.0);
        const double p3 = req.option_double("Param3", 2.0);
        const uint64_t seed = static_cast<uint64_t>(std::max(0, req.option_int("Seed", 42)));
        const std::string save_name = req.option_str("SaveName", "RANDOM");

        st::math::StatRng rng(seed);
        std::vector<double> vals(n, 0.0);

        if (dist == "normal" || dist == "gaussian") {
            const double sd = std::max(p2, 0.0);
            for (size_t i = 0; i < n; ++i) vals[i] = rng.normal(p1, sd);
        } else if (dist == "lognormal") {
            const double sd = std::max(p2, 0.0);
            for (size_t i = 0; i < n; ++i) vals[i] = rng.lognormal(p1, sd);
        } else if (dist == "uniform") {
            for (size_t i = 0; i < n; ++i) vals[i] = rng.uniform(p1, p2);
        } else if (dist == "exponential" || dist == "exp") {
            const double rate = (p1 > 0.0) ? p1 : 1.0;
            for (size_t i = 0; i < n; ++i) vals[i] = rng.exponential(rate);
        } else if (dist == "weibull") {
            const double shape = (p1 > 0.0) ? p1 : 1.5;
            const double scale = (p2 > 0.0) ? p2 : 1.0;
            for (size_t i = 0; i < n; ++i) vals[i] = rng.weibull(shape, scale);
        } else if (dist == "gamma") {
            const double shape = (p1 > 0.0) ? p1 : 2.0;
            const double scale = (p2 > 0.0) ? p2 : 1.0;
            for (size_t i = 0; i < n; ++i) vals[i] = rng.gamma(shape, scale);
        } else if (dist == "beta") {
            const double a = (p1 > 0.0) ? p1 : 2.0;
            const double b = (p2 > 0.0) ? p2 : 5.0;
            for (size_t i = 0; i < n; ++i) vals[i] = rng.beta(a, b);
        } else if (dist == "chisquared" || dist == "chi2") {
            const double df = (p1 > 0.0) ? p1 : 5.0;
            for (size_t i = 0; i < n; ++i) vals[i] = rng.chi2(df);
        } else if (dist == "studentt" || dist == "t") {
            const double df = (p1 > 0.0) ? p1 : 10.0;
            for (size_t i = 0; i < n; ++i) vals[i] = rng.student_t(df);
        } else if (dist == "fisherf" || dist == "f") {
            const double df1 = (p1 > 0.0) ? p1 : 5.0;
            const double df2 = (p2 > 0.0) ? p2 : 10.0;
            for (size_t i = 0; i < n; ++i) vals[i] = rng.fisher_f(df1, df2);
        } else if (dist == "cauchy") {
            const double scale = (p2 > 0.0) ? p2 : 1.0;
            for (size_t i = 0; i < n; ++i) vals[i] = rng.cauchy(p1, scale);
        } else if (dist == "laplace") {
            const double scale = (p2 > 0.0) ? p2 : 1.0;
            for (size_t i = 0; i < n; ++i) vals[i] = rng.laplace(p1, scale);
        } else if (dist == "logistic") {
            const double scale = (p2 > 0.0) ? p2 : 1.0;
            for (size_t i = 0; i < n; ++i) vals[i] = rng.logistic(p1, scale);
        } else if (dist == "triangular") {
            const double a = p1;
            const double c = p2;
            const double b = (p3 > a) ? p3 : (a + 2.0);
            for (size_t i = 0; i < n; ++i) vals[i] = sample_triangular(rng, a, c, b);
        } else if (dist == "poisson") {
            const double lam = (p1 > 0.0) ? p1 : 3.0;
            for (size_t i = 0; i < n; ++i) vals[i] = static_cast<double>(rng.poisson(lam));
        } else if (dist == "binomial") {
            const int64_t trials = std::max<int64_t>(1, static_cast<int64_t>(std::llround(p1 > 0.0 ? p1 : 10.0)));
            const double prob = std::clamp(p2, 0.0, 1.0);
            for (size_t i = 0; i < n; ++i) vals[i] = static_cast<double>(rng.binomial(trials, prob));
        } else if (dist == "geometric") {
            const double prob = std::clamp(p1 > 0.0 ? p1 : 0.5, 1e-6, 1.0);
            for (size_t i = 0; i < n; ++i) vals[i] = static_cast<double>(rng.geometric(prob));
        } else if (dist == "negativebinomial" || dist == "negbinom") {
            const int64_t r = std::max<int64_t>(1, static_cast<int64_t>(std::llround(p1 > 0.0 ? p1 : 5.0)));
            const double prob = std::clamp(p2, 1e-6, 1.0);
            for (size_t i = 0; i < n; ++i) vals[i] = static_cast<double>(rng.negative_binomial(r, prob));
        } else {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Unsupported distribution: " + dist_raw);
        }

        const auto stats = st::math::compute_summary_stats(vals);
        const auto sorted = st::math::clean_and_sort(vals);

        ProcedureOutput out;
        out.procedure_id = "MC_RNG";
        out.title = "Random Number Generation: " + dist_raw + " (n=" + std::to_string(n) + ")";
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["mean"] = stats.mean;
        out.scalars["stddev"] = stats.stddev;
        out.scalars["median"] = stats.median;
        out.scalars["min"] = stats.minimum;
        out.scalars["max"] = stats.maximum;
        out.analysis_summary = "Generated " + std::to_string(n) + " " + dist_raw +
            " variates (seed=" + std::to_string(seed) + "): mean = " + fmt_num(stats.mean) +
            ", SD = " + fmt_num(stats.stddev) + ", median = " + fmt_num(stats.median) + ".";

        if (req.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Sample Summary Statistics";
            t.headers = {"Statistic", "Value"};
            t.rows = {
                {cell_str("Distribution"), cell_str(dist_raw)},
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
            {"LowerSpec", "Lower Spec Limit (LSL)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, ""},
            {"UpperSpec", "Upper Spec Limit (USL)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, ""},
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
        if (req.options.contains("Inputs") && req.options["Inputs"].is_array() && !req.options["Inputs"].empty()) {
            int idx = 1;
            for (const auto& item : req.options["Inputs"]) {
                InputDef d;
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
        const int n_int = std::clamp(req.option_int("N", 2000), 10, 500000);
        const auto n = static_cast<size_t>(n_int);
        const uint64_t seed = static_cast<uint64_t>(std::max(0, req.option_int("Seed", 42)));
        st::math::StatRng rng(seed);

        const size_t k = defs.size();
        std::vector<std::vector<double>> xs(k, std::vector<double>(n, 0.0));
        for (size_t j = 0; j < k; ++j) {
            for (size_t i = 0; i < n; ++i) {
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
        const double lsl = req.option_double("LowerSpec", 0.0);
        const double usl = req.option_double("UpperSpec", 0.0);
        size_t n_below = 0, n_above = 0;
        if (check_specs && !sorted.empty()) {
            for (double v : sorted) {
                if (v < lsl) ++n_below;
                if (usl > lsl && v > usl) ++n_above;
            }
        }
        const double p_oos = (!sorted.empty())
            ? (static_cast<double>(n_below + n_above) / static_cast<double>(sorted.size()))
            : 0.0;

        ProcedureOutput out;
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
                t.rows.push_back({cell_str("P(Y < LSL)"), cell_num(static_cast<double>(n_below) / static_cast<double>(std::max<size_t>(1, sorted.size())))});
                if (usl > lsl) {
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
                p.ref_lines.push_back({false, lsl, "LSL", "#DC2626", "dash"});
                if (usl > lsl) p.ref_lines.push_back({false, usl, "USL", "#DC2626", "dash"});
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
        const int horizon = std::clamp(req.option_int("Horizon", 20), 1, 500);
        const int n_paths = std::clamp(req.option_int("Paths", 500), 10, 50000);
        const int d_ord = std::clamp(req.option_int("DiffOrder", 0), 0, 2);
        const uint64_t seed = static_cast<uint64_t>(std::max(0, req.option_int("Seed", 42)));

        std::vector<double> phi = parse_double_list(req.option_str("ARCoeffs", "0.7"));
        double intercept = req.option_double("Constant", 0.0);
        double sigma = std::max(1e-6, req.option_double("Sigma", 1.0));
        std::vector<double> seed_hist;

        const std::string col_name = req.input_str("Data");
        if (!col_name.empty()) {
            const auto hist = extract_series(databook, req, "Data");
            if (hist.size() >= 6) {
                const std::vector<double> work = (d_ord > 0) ? st::math::difference(hist, d_ord, 0) : hist;
                const int p_fit = std::clamp(req.option_int("AROrder", 1), 1, std::max(1, static_cast<int>(work.size()) - 3));
                auto fit = st::math::fit_ar(work, p_fit, 1, 0.95, true);
                if (fit) {
                    phi = fit->phi;
                    intercept = fit->intercept;
                    sigma = std::sqrt(std::max(fit->sigma2, 1e-12));
                    const size_t keep = std::min(work.size(), phi.size());
                    seed_hist.assign(work.end() - static_cast<std::ptrdiff_t>(keep), work.end());
                }
            }
        }
        if (phi.empty()) phi = {0.7};
        const size_t p = phi.size();
        const double init_level = (seed_hist.empty() && !col_name.empty()) ? 0.0 : 0.0;
        if (seed_hist.size() < p) {
            seed_hist.assign(p, intercept / std::max(1e-6, 1.0 - std::accumulate(phi.begin(), phi.end(), 0.0)));
        }

        // Simulate paths: store values per step for quantile calculation
        st::math::StatRng rng(seed);
        std::vector<std::vector<double>> by_step(static_cast<size_t>(horizon));
        for (auto& v : by_step) v.reserve(static_cast<size_t>(n_paths));
        std::vector<double> terminal(static_cast<size_t>(n_paths), 0.0);

        // Optional history anchor if Data provided and d > 0
        double last_obs = init_level;
        if (!col_name.empty()) {
            const auto hist = extract_series(databook, req, "Data");
            if (!hist.empty()) last_obs = hist.back();
        }

        for (int s = 0; s < n_paths; ++s) {
            std::vector<double> buf = seed_hist;
            double level = last_obs;
            double slope = 0.0;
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
            {"mvn_cols", "Simulated Columns", "MVN_1", "One column per dimension"}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const int n = std::clamp(req.option_int("N", 1000), 10, 200000);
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
            const auto mu_vec = parse_double_list(req.option_str("Means", "0,0"));
            const auto cov_vec = parse_double_list(req.option_str("Covariance", "1,0.5,0.5,1"));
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
// 20. KRIGING — 2D Ordinary Kriging (delegation-ready engine struct)
// -----------------------------------------------------------------------------
struct VariogramParams {
    std::string model{"spherical"};  // "spherical", "exponential", "gaussian"
    double nugget{0.0};
    double sill{1.0};   // total sill (>= nugget)
    double range{1.0};  // positive range
};

// Clean, standalone 2D Ordinary Kriging solver structured for future delegation
// to GeostatWorkbench (gw::kriging).
struct OrdinaryKrigingEngine {
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    VariogramParams params;
    Eigen::MatrixXd kriging_matrix_inv_source;
    Eigen::PartialPivLU<Eigen::MatrixXd> lu;
    Eigen::VectorXd rhs_z;
    bool ready{false};

    [[nodiscard]] static double semivariogram(double h, const VariogramParams& vp) {
        if (h <= 0.0) return 0.0;
        const double partial_sill = std::max(0.0, vp.sill - vp.nugget);
        const double r = std::max(vp.range, 1e-12);
        const double hr = h / r;
        if (vp.model == "exponential") {
            return vp.nugget + partial_sill * (1.0 - std::exp(-3.0 * hr));
        }
        if (vp.model == "gaussian") {
            return vp.nugget + partial_sill * (1.0 - std::exp(-3.0 * hr * hr));
        }
        // Spherical (default)
        if (hr >= 1.0) return vp.nugget + partial_sill;
        return vp.nugget + partial_sill * (1.5 * hr - 0.5 * hr * hr * hr);
    }

    [[nodiscard]] static double covariance(double h, const VariogramParams& vp) {
        return std::max(0.0, vp.sill - semivariogram(h, vp));
    }

    bool fit() {
        const auto n = static_cast<Eigen::Index>(x.size());
        if (n < 3) return false;
        Eigen::MatrixXd K(n + 1, n + 1);
        K.setZero();
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index j = i; j < n; ++j) {
                const double dx = x[static_cast<size_t>(i)] - x[static_cast<size_t>(j)];
                const double dy = y[static_cast<size_t>(i)] - y[static_cast<size_t>(j)];
                const double h = std::sqrt(dx * dx + dy * dy);
                const double c = (i == j) ? (params.sill + 1e-10 * std::max(params.sill, 1.0)) : covariance(h, params);
                K(i, j) = c;
                K(j, i) = c;
            }
            K(i, n) = 1.0;
            K(n, i) = 1.0;
        }
        K(n, n) = 0.0;
        kriging_matrix_inv_source = K;
        lu.compute(K);
        rhs_z.resize(n + 1);
        for (Eigen::Index i = 0; i < n; ++i) rhs_z(i) = z[static_cast<size_t>(i)];
        rhs_z(n) = 0.0;
        ready = true;
        return true;
    }

    [[nodiscard]] std::pair<double, double> predict(double px, double py) const {
        if (!ready) return {kNaN, kNaN};
        const auto n = static_cast<Eigen::Index>(x.size());
        Eigen::VectorXd k0(n + 1);
        for (Eigen::Index i = 0; i < n; ++i) {
            const double dx = x[static_cast<size_t>(i)] - px;
            const double dy = y[static_cast<size_t>(i)] - py;
            const double h = std::sqrt(dx * dx + dy * dy);
            k0(i) = covariance(h, params);
        }
        k0(n) = 1.0;
        const Eigen::VectorXd w = lu.solve(k0);
        double est = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) {
            est += w(i) * z[static_cast<size_t>(i)];
        }
        const double var = std::max(0.0, params.sill - w.dot(k0));
        return {est, var};
    }

    // Leave-one-out cross-validation via Dubrule's exact formula using K^{-1}.
    [[nodiscard]] std::vector<double> loocv_errors() const {
        const auto n = static_cast<Eigen::Index>(x.size());
        std::vector<double> errs(static_cast<size_t>(n), 0.0);
        if (!ready) return errs;
        const Eigen::MatrixXd Kinv = lu.inverse();
        const Eigen::VectorXd alpha = Kinv * rhs_z;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double diag = Kinv(i, i);
            errs[static_cast<size_t>(i)] = (std::abs(diag) > 1e-15) ? (alpha(i) / diag) : 0.0;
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
             "Total sill (0 = sample variance)"},
            {"Range", "Range (a, 0=auto)", OptionKind::Double, 0.0, 0.0, 1e12, true, {},
             "Effective range (0 = 50% of spatial diameter)"},
            {"GridX", "Grid Columns (nx)", OptionKind::Int, 25, 5.0, 100.0, true, {}, ""},
            {"GridY", "Grid Rows (ny)", OptionKind::Int, 25, 5.0, 100.0, true, {}, ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Variogram & Cross-Validation Summary", OutputKind::Table, true, {}},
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
        const auto* xc = databook.resolve_column(req.input_str("X"));
        const auto* yc = databook.resolve_column(req.input_str("Y"));
        const auto* zc = databook.resolve_column(req.input_str("Z"));
        if (!xc || !yc || !zc) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "X, Y, and Z columns are required");
        }
        std::vector<std::vector<double>> aligned;
        if (!extract_aligned_columns({xc, yc, zc}, req, aligned) || aligned[0].size() < 4) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "KRIGING requires at least 4 complete (X, Y, Z) points");
        }

        const size_t n = aligned[0].size();
        const auto [xmin_it, xmax_it] = std::minmax_element(aligned[0].begin(), aligned[0].end());
        const auto [ymin_it, ymax_it] = std::minmax_element(aligned[1].begin(), aligned[1].end());
        const double xmin = *xmin_it, xmax = *xmax_it;
        const double ymin = *ymin_it, ymax = *ymax_it;
        const double diag = std::sqrt((xmax - xmin) * (xmax - xmin) + (ymax - ymin) * (ymax - ymin));
        const auto z_stats = st::math::compute_summary_stats(aligned[2]);

        VariogramParams vp;
        vp.model = to_lower_copy(req.option_str("Variogram", "Spherical"));
        vp.nugget = std::max(0.0, req.option_double("Nugget", 0.0));
        const double opt_sill = req.option_double("Sill", 0.0);
        const double opt_range = req.option_double("Range", 0.0);
        vp.sill = (opt_sill > 0.0) ? std::max(opt_sill, vp.nugget + 1e-9) : std::max(z_stats.variance, vp.nugget + 1e-6);
        vp.range = (opt_range > 0.0) ? opt_range : std::max(0.5 * diag, 1e-6);

        OrdinaryKrigingEngine engine;
        engine.x = std::move(aligned[0]);
        engine.y = std::move(aligned[1]);
        engine.z = std::move(aligned[2]);
        engine.params = vp;
        if (!engine.fit()) {
            return st::core::make_error(st::core::ErrorCode::SingularMatrix, "Failed to assemble Kriging matrix");
        }

        // Exactness / LOOCV diagnostics
        const auto cv_err = engine.loocv_errors();
        double cv_me = 0.0, cv_mae = 0.0, cv_mse = 0.0;
        std::vector<double> cv_pred(n);
        for (size_t i = 0; i < n; ++i) {
            cv_pred[i] = engine.z[i] - cv_err[i];
            cv_me += cv_err[i];
            cv_mae += std::abs(cv_err[i]);
            cv_mse += cv_err[i] * cv_err[i];
        }
        cv_me /= static_cast<double>(n);
        cv_mae /= static_cast<double>(n);
        cv_mse /= static_cast<double>(n);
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
            t.footnotes.push_back("Engine structured via OrdinaryKrigingEngine for seamless GeostatWorkbench delegation.");
            out.tables.push_back(std::move(t));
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
            PlotSeries s{"LOOCV", PlotKind::Scatter, cv_pred, engine.z};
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

}  // namespace st::proc::detail
