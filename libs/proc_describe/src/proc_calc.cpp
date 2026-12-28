// =============================================================================
//  proc_calc.cpp — PROBDIST, SAMPDIST, SIXSIGMA, BOXCOXREG, POWERTRANS
// =============================================================================

#include "describe_helpers.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace st::proc {

using namespace st::engine;
using namespace st::proc::detail;

namespace {

double boxcox_transform(double y, double lam) {
    if (std::abs(lam) < 1e-7) return std::log(y);
    return (std::pow(y, lam) - 1.0) / lam;
}

double yeojohnson_transform(double y, double lam) {
    if (y >= 0.0) {
        if (std::abs(lam) < 1e-7) return std::log1p(y);
        return (std::pow(y + 1.0, lam) - 1.0) / lam;
    } else {
        const double l2 = 2.0 - lam;
        if (std::abs(l2) < 1e-7) return -std::log1p(-y);
        return -(std::pow(1.0 - y, l2) - 1.0) / l2;
    }
}

double yeojohnson_profile_ll(const std::vector<double>& y, double lam) {
    const std::size_t n = y.size();
    const double nd = static_cast<double>(n);
    std::vector<double> yt(n);
    double sum = 0.0;
    double jac = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        yt[i] = yeojohnson_transform(y[i], lam);
        sum += yt[i];
        if (y[i] >= 0.0) jac += (lam - 1.0) * std::log1p(y[i]);
        else jac += (1.0 - lam) * std::log1p(-y[i]);
    }
    const double mean = sum / nd;
    double ss = 0.0;
    for (double v : yt) {
        const double d = v - mean;
        ss += d * d;
    }
    const double var = std::max(ss / nd, 1e-30);
    return -0.5 * nd * std::log(var) + jac;
}

// =============================================================================
//  19. PROBDIST — Interactive Probability Distributions Calculator
// =============================================================================
class ProbDistProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "PROBDIST",
            "Probability Distributions",
            "Describe/Probability Distributions/Probability Distributions",
            "Describe",
            "Computes PDF/PMF, CDF, upper tail probability, and inverse CDF (quantiles) for 15 continuous and discrete distributions with curve plot.",
            "Probability Distributions.md",
            {"pdf", "cdf", "quantile", "normal", "t", "chi2", "f", "binomial", "poisson"},
            {"PROBCALC", "DISTRIBUTIONS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"distribution", "Distribution", OptionKind::Enum, "Normal", 0.0, 0.0, false,
             {"Normal", "StudentT", "ChiSquared", "FisherF", "Weibull", "Gamma", "Beta",
              "Poisson", "Binomial", "Exponential", "Logistic", "Uniform", "Laplace", "Cauchy", "Pareto"},
             "Probability distribution family"},
            {"param1", "Parameter 1", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "First parameter (e.g. mean, df, shape, lambda, n, min)"},
            {"param2", "Parameter 2", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Second parameter (e.g. sigma, df2, scale, b, p, max)"},
            {"x", "Value x", OptionKind::Double, 1.96, 0.0, 0.0, false, {}, "Point at which to evaluate PDF/CDF"},
            {"p", "Cumulative probability p", OptionKind::Double, 0.975, 1e-6, 1.0 - 1e-6, true, {}, "Probability for inverse CDF quantile"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"values", "Distribution Values", OutputKind::Table, true, {}},
            {"quantiles", "Critical Values Table", OutputKind::Table, true, {}},
            {"pdf_plot", "Density / Mass Curve", OutputKind::Plot, true, {}},
            {"cdf_plot", "Cumulative Distribution Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& /*databook*/,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto dk = parse_dist_kind(request.option_str("distribution", "Normal"));
        const double p1 = request.option_double("param1", 0.0);
        const double p2 = request.option_double("param2", 1.0);
        const double x_eval = request.option_double("x", 0.0);
        const double prob = std::clamp(request.option_double("p", 0.975), 1e-9, 1.0 - 1e-9);

        std::vector<double> params;
        bool discrete = false;
        switch (dk) {
            case st::math::DistKind::ChiSquared:
            case st::math::DistKind::StudentT:
                params = {std::max(p1, 1.0)};
                break;
            case st::math::DistKind::Exponential:
            case st::math::DistKind::Geometric:
                params = {std::max(p1, 1e-6)};
                break;
            case st::math::DistKind::Poisson:
                params = {std::max(p1, 1e-6)};
                discrete = true;
                break;
            case st::math::DistKind::Binomial:
                params = {std::max(std::floor(p1), 1.0), std::clamp(p2, 1e-6, 1.0 - 1e-6)};
                discrete = true;
                break;
            case st::math::DistKind::NegativeBinomial:
                params = {std::max(p1, 1e-6), std::clamp(p2, 1e-6, 1.0 - 1e-6)};
                discrete = true;
                break;
            case st::math::DistKind::Uniform:
                params = {p1, std::max(p2, p1 + 1e-6)};
                break;
            default:
                params = {p1, std::max(p2, 1e-6)};
                break;
        }

        const double pdf_v = st::math::dist_pdf(dk, x_eval, params);
        const double cdf_v = st::math::dist_cdf(dk, x_eval, params);
        const double sf_v = 1.0 - cdf_v;
        const double inv_v = st::math::dist_quantile(dk, prob, params);

        ProcedureOutput out;
        out.procedure_id = "PROBDIST";
        out.title = "Probability Distribution - " + dist_kind_label(dk);
        out.scalars["pdf"] = pdf_v;
        out.scalars["cdf"] = cdf_v;
        out.scalars["upper_tail"] = sf_v;
        out.scalars["quantile"] = inv_v;

        if (request.output_enabled("values")) {
            TableOutput t;
            t.key = "values";
            t.title = dist_kind_label(dk) + " Evaluation";
            t.headers = {"Quantity", "Value"};
            t.rows = {
                {"Distribution", dist_kind_label(dk)},
                {"x", x_eval},
                {discrete ? "PMF P(X = x)" : "PDF f(x)", pdf_v},
                {"CDF P(X <= x)", cdf_v},
                {"Upper tail P(X > x)", sf_v},
                {"Probability p", prob},
                {"Inverse CDF F^-1(p)", inv_v}
            };
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("quantiles")) {
            TableOutput t;
            t.key = "quantiles";
            t.title = "Selected Quantiles";
            t.headers = {"Cumulative Prob.", "Quantile"};
            for (double q : {0.005, 0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99, 0.995}) {
                t.rows.push_back({q, st::math::dist_quantile(dk, q, params)});
            }
            out.tables.push_back(std::move(t));
        }

        // Curve range
        double xlo = st::math::dist_quantile(dk, 0.001, params);
        double xhi = st::math::dist_quantile(dk, 0.999, params);
        if (!std::isfinite(xlo) || !std::isfinite(xhi) || xhi <= xlo) {
            xlo = -4.0; xhi = 4.0;
        }
        if (dk == st::math::DistKind::Cauchy) {
            xlo = params[0] - 10.0 * params[1];
            xhi = params[0] + 10.0 * params[1];
        }

        if (request.output_enabled("pdf_plot")) {
            PlotSpec p;
            p.key = "pdf_plot";
            p.title = dist_kind_label(dk) + (discrete ? " PMF" : " PDF");
            p.kind = discrete ? PlotKind::Bar : PlotKind::Line;
            p.x_label = "x";
            p.y_label = discrete ? "P(X = x)" : "Density";
            PlotSeries s;
            s.name = dist_kind_label(dk);
            s.kind = discrete ? PlotKind::Bar : PlotKind::Line;
            if (discrete) {
                const int lo = static_cast<int>(std::max(0.0, std::floor(xlo)));
                const int hi = static_cast<int>(std::min(static_cast<double>(lo + 200), std::ceil(xhi)));
                for (int k = lo; k <= hi; ++k) {
                    s.x.push_back(static_cast<double>(k));
                    s.y.push_back(st::math::dist_pdf(dk, static_cast<double>(k), params));
                }
            } else {
                for (int i = 0; i < 150; ++i) {
                    const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 149.0;
                    s.x.push_back(x);
                    s.y.push_back(st::math::dist_pdf(dk, x, params));
                }
                s.show_markers = false;
                s.show_line = true;
            }
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({false, x_eval, "x", "#DC2626", "dash"});
            out.plots.push_back(std::move(p));
        }

        if (request.output_enabled("cdf_plot")) {
            PlotSpec p;
            p.key = "cdf_plot";
            p.title = dist_kind_label(dk) + " CDF";
            p.kind = PlotKind::Line;
            p.x_label = "x";
            p.y_label = "F(x)";
            PlotSeries s;
            s.name = "CDF";
            s.kind = PlotKind::Line;
            for (int i = 0; i < 120; ++i) {
                const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 119.0;
                s.x.push_back(x);
                s.y.push_back(st::math::dist_cdf(dk, x, params));
            }
            s.show_markers = false;
            s.show_line = true;
            s.color = palette_color(2);
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({true, prob, "p", "#DC2626", "dash"});
            out.plots.push_back(std::move(p));
        }

        out.analysis_summary = dist_kind_label(dk) + ": F(" + fmt_num(x_eval) + ") = " +
                               fmt_num(cdf_v) + ", F^-1(" + fmt_num(prob) + ") = " + fmt_num(inv_v) + ".";
        return out;
    }
};

// =============================================================================
//  20. SAMPDIST — Sampling Distributions Calculator
// =============================================================================
class SampDistProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "SAMPDIST",
            "Sampling Distributions",
            "Describe/Probability Distributions/Sampling Distributions",
            "Describe",
            "Computes exact/asymptotic sampling distribution, standard error, critical values, and confidence interval for a sample mean, variance, or proportion.",
            "Sampling Distributions.md",
            {"sampling", "standard-error", "mean", "variance", "proportion"},
            {"SAMPLINGDIST"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"statistic", "Statistic", OptionKind::Enum, "Mean", 0.0, 0.0, false,
             {"Mean", "Variance", "Proportion"}, "Target sampling statistic"},
            {"n", "Sample size (n)", OptionKind::Int, 30, 2.0, 1000000.0, true, {}, "Sample size"},
            {"mean", "Population mean / proportion", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Population mean (or p for Proportion)"},
            {"stddev", "Population std. dev.", OptionKind::Double, 1.0, 1e-9, 1e12, true, {}, "Population standard deviation"},
            {"confidence_level", "Confidence level (%)", OptionKind::Double, 95.0, 50.0, 99.99, true, {}, "Interval confidence level"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Sampling Distribution Summary", OutputKind::Table, true, {}},
            {"plot", "Sampling Density Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& /*databook*/,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const std::string stat_type = request.option_str("statistic", "Mean");
        const int n_int = std::max(2, request.option_int("n", 30));
        const double n = static_cast<double>(n_int);
        const double mu = request.option_double("mean", 0.0);
        const double sigma = std::max(request.option_double("stddev", 1.0), 1e-9);
        const double conf = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));
        const double alpha = 1.0 - conf;

        double center = 0.0, se = 0.0, lo = 0.0, hi = 0.0;
        std::string dist_desc;
        PlotSpec p;
        p.key = "plot";
        p.kind = PlotKind::Line;
        PlotSeries s;
        s.kind = PlotKind::Line;
        s.show_markers = false;
        s.show_line = true;
        s.color = palette_color(0);

        if (stat_type == "Variance") {
            const double df = n - 1.0;
            const double var = sigma * sigma;
            center = var;
            se = var * std::sqrt(2.0 / df);
            lo = var * st::math::chi2_quantile(alpha * 0.5, df) / df;
            hi = var * st::math::chi2_quantile(1.0 - alpha * 0.5, df) / df;
            dist_desc = "Scaled Chi-Squared (df = " + std::to_string(n_int - 1) + ")";
            p.title = "Sampling Distribution of Sample Variance (n=" + std::to_string(n_int) + ")";
            p.x_label = "s^2";
            p.y_label = "Density";
            s.name = "s^2 PDF";
            const double xlo = std::max(1e-9, var * st::math::chi2_quantile(0.001, df) / df);
            const double xhi = var * st::math::chi2_quantile(0.999, df) / df;
            for (int i = 0; i < 120; ++i) {
                const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 119.0;
                const double c = df * x / var;
                s.x.push_back(x);
                s.y.push_back(st::math::dist_pdf(st::math::DistKind::ChiSquared, c, {df}) * (df / var));
            }
        } else if (stat_type == "Proportion") {
            const double prop = std::clamp(mu > 0.0 && mu < 1.0 ? mu : 0.5, 1e-6, 1.0 - 1e-6);
            center = prop;
            se = std::sqrt(prop * (1.0 - prop) / n);
            const double z = st::math::normal_quantile(1.0 - alpha * 0.5);
            lo = std::max(0.0, prop - z * se);
            hi = std::min(1.0, prop + z * se);
            dist_desc = "Normal Approximation N(p, p(1-p)/n)";
            p.title = "Sampling Distribution of Proportion (n=" + std::to_string(n_int) + ")";
            p.x_label = "p-hat";
            p.y_label = "Density";
            s.name = "p-hat PDF";
            const double xlo = std::max(0.0, prop - 4.0 * se);
            const double xhi = std::min(1.0, prop + 4.0 * se);
            for (int i = 0; i < 120; ++i) {
                const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 119.0;
                s.x.push_back(x);
                s.y.push_back(st::math::normal_pdf(x, prop, se));
            }
        } else {
            center = mu;
            se = sigma / std::sqrt(n);
            const double z = st::math::normal_quantile(1.0 - alpha * 0.5);
            lo = mu - z * se;
            hi = mu + z * se;
            dist_desc = "Normal N(mu, sigma^2/n)";
            p.title = "Sampling Distribution of Sample Mean (n=" + std::to_string(n_int) + ")";
            p.x_label = "x-bar";
            p.y_label = "Density";
            s.name = "x-bar PDF";
            const double xlo = mu - 4.0 * se;
            const double xhi = mu + 4.0 * se;
            for (int i = 0; i < 120; ++i) {
                const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 119.0;
                s.x.push_back(x);
                s.y.push_back(st::math::normal_pdf(x, mu, se));
            }
        }

        p.series.push_back(std::move(s));
        p.ref_lines.push_back({false, lo, "Lower", "#DC2626", "dash"});
        p.ref_lines.push_back({false, hi, "Upper", "#DC2626", "dash"});

        ProcedureOutput out;
        out.procedure_id = "SAMPDIST";
        out.title = "Sampling Distribution - " + stat_type;
        out.scalars["expected_value"] = center;
        out.scalars["std_error"] = se;
        out.scalars["lower_bound"] = lo;
        out.scalars["upper_bound"] = hi;

        if (request.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Sampling Distribution of " + stat_type;
            t.headers = {"Quantity", "Value"};
            t.rows = {
                {"Distribution", dist_desc},
                {"Sample size (n)", static_cast<std::int64_t>(n_int)},
                {"Expected value", center},
                {"Standard error", se},
                {"Confidence level (%)", conf * 100.0},
                {"Lower bound", lo},
                {"Upper bound", hi}
            };
            out.tables.push_back(std::move(t));
        }
        if (request.output_enabled("plot")) out.plots.push_back(std::move(p));
        out.analysis_summary = stat_type + " (n=" + std::to_string(n_int) + "): E=" + fmt_num(center) +
                               ", SE=" + fmt_num(se) + ", " + fmt_num(conf * 100.0, 4) + "% interval [" +
                               fmt_num(lo) + ", " + fmt_num(hi) + "].";
        return out;
    }
};

// =============================================================================
//  21. SIXSIGMA — Six Sigma Calculator
// =============================================================================
class SixSigmaProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "SIXSIGMA",
            "Six Sigma Calculator",
            "Describe/Quality/Six Sigma Calculator",
            "Describe",
            "Computes DPU, DPO, DPMO, defect-free yield, rolled throughput yield, long-term Z, and short-term sigma level (with configurable Z-shift).",
            "Six Sigma Calculator.md",
            {"sixsigma", "dpmo", "dpu", "dpo", "yield", "sigma-level"},
            {"DPMO", "SIGMACALC"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"units", "Units inspected (U)", OptionKind::Double, 1000.0, 1.0, 1e12, true, {}, "Total units inspected"},
            {"opportunities", "Opportunities per unit (O)", OptionKind::Double, 5.0, 1.0, 1e9, true, {}, "Defect opportunities per unit"},
            {"defects", "Defects observed (D)", OptionKind::Double, 17.0, 0.0, 1e12, true, {}, "Total defects observed"},
            {"z_shift", "Z-shift (typically 1.5)", OptionKind::Double, 1.5, 0.0, 3.0, true, {}, "Short-to-long-term sigma shift"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"metrics", "Six Sigma Metrics", OutputKind::Table, true, {}},
            {"benchmark", "Sigma Level Benchmark Table", OutputKind::Table, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& /*databook*/,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const double units = std::max(request.option_double("units", 1000.0), 1.0);
        const double opps = std::max(request.option_double("opportunities", 1.0), 1.0);
        const double defects = std::max(request.option_double("defects", 0.0), 0.0);
        const double z_shift = request.option_double("z_shift", 1.5);

        const double total_opps = units * opps;
        const double dpu = defects / units;
        const double dpo = std::clamp(defects / total_opps, 0.0, 1.0);
        const double dpmo = dpo * 1'000'000.0;
        const double yield = 1.0 - dpo;
        const double rty = std::exp(-dpu);
        const double z_lt = st::math::normal_quantile(std::clamp(yield, 1e-12, 1.0 - 1e-12));
        const double z_st = z_lt + z_shift;

        ProcedureOutput out;
        out.procedure_id = "SIXSIGMA";
        out.title = "Six Sigma Calculator";
        out.scalars["dpu"] = dpu;
        out.scalars["dpo"] = dpo;
        out.scalars["dpmo"] = dpmo;
        out.scalars["yield"] = yield;
        out.scalars["yield_pct"] = yield * 100.0;
        out.scalars["rty"] = rty;
        out.scalars["z_lt"] = z_lt;
        out.scalars["sigma_level"] = z_st;

        if (request.output_enabled("metrics")) {
            TableOutput t;
            t.key = "metrics";
            t.title = "Six Sigma Defect & Capability Metrics";
            t.headers = {"Metric", "Value"};
            t.rows = {
                {"Units inspected (U)", units},
                {"Opportunities per unit (O)", opps},
                {"Total opportunities (U*O)", total_opps},
                {"Defects observed (D)", defects},
                {"DPU (Defects Per Unit)", dpu},
                {"DPO (Defects Per Opportunity)", dpo},
                {"DPMO (Defects Per Million Opp.)", dpmo},
                {"Yield (%)", yield * 100.0},
                {"Rolled Throughput Yield (exp(-DPU)) (%)", rty * 100.0},
                {"Long-term Sigma (Z_lt)", z_lt},
                {"Z-shift", z_shift},
                {"Short-term Sigma Level (Z_st)", z_st}
            };
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("benchmark")) {
            TableOutput t;
            t.key = "benchmark";
            t.title = "Reference Sigma Levels (with Z-shift = " + fmt_num(z_shift, 2) + ")";
            t.headers = {"Sigma Level (ST)", "DPMO", "Yield (%)"};
            for (double sig : {2.0, 3.0, 4.0, 5.0, 6.0}) {
                const double y = st::math::normal_cdf(sig - z_shift);
                t.rows.push_back({sig, (1.0 - y) * 1'000'000.0, y * 100.0});
            }
            out.tables.push_back(std::move(t));
        }

        out.analysis_summary = "DPMO = " + fmt_num(dpmo, 6) + ", Yield = " + fmt_num(yield * 100.0, 5) +
                               "%, Sigma Level = " + fmt_num(z_st, 4) + " (Z_shift = " + fmt_num(z_shift, 2) + ").";
        return out;
    }
};

// =============================================================================
//  22. BOXCOXREG — Box-Cox Transformation Optimization
// =============================================================================
class BoxCoxProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "BOXCOXREG",
            "Box-Cox Transformation",
            "Describe/Numeric Data/Box-Cox Transformations",
            "Describe",
            "Estimates optimal Box-Cox power parameter lambda by maximizing the profile log-likelihood, computes 95% profile CI, plots profile curve, and saves transformed column.",
            "Box-Cox Transformations.md",
            {"boxcox", "transformation", "normality", "lambda", "power"},
            {"BOXCOX"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Positive numeric column (auto-shifted if <= 0)", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"lambda_min", "Lambda min", OptionKind::Double, -3.0, -5.0, 0.0, true, {}, "Minimum lambda search bound"},
            {"lambda_max", "Lambda max", OptionKind::Double, 3.0, 0.0, 5.0, true, {}, "Maximum lambda search bound"},
            {"shift", "Additive shift (c)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Optional positive shift added to Data"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Box-Cox Optimization Summary", OutputKind::Table, true, {}},
            {"profile_plot", "Profile Log-Likelihood", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"transformed", "Box-Cox transformed values", "BOXCOX_DATA", "Transformed column at optimal lambda"}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto& col = *data_res;
        if (col.values.size() < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 3 observations required");
        }

        double shift = request.option_double("shift", 0.0);
        double min_v = *std::min_element(col.values.begin(), col.values.end());
        ProcedureOutput out;
        out.procedure_id = "BOXCOXREG";
        out.title = "Box-Cox Transformation - " + col.name;

        if (min_v + shift <= 0.0) {
            shift = -min_v + 1.0;
            out.warnings.push_back("Data contains non-positive values; applied automatic shift c = " + fmt_num(shift) + ".");
        }

        const std::size_t n = col.values.size();
        const double nd = static_cast<double>(n);
        std::vector<double> ys(n), lny(n);
        double sum_lny = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            ys[i] = col.values[i] + shift;
            lny[i] = std::log(ys[i]);
            sum_lny += lny[i];
        }

        auto profile_ll = [&](double lam) -> double {
            double sum = 0.0;
            std::vector<double> yt(n);
            for (std::size_t i = 0; i < n; ++i) {
                yt[i] = boxcox_transform(ys[i], lam);
                sum += yt[i];
            }
            const double mean = sum / nd;
            double ss = 0.0;
            for (double v : yt) {
                const double d = v - mean;
                ss += d * d;
            }
            const double var = std::max(ss / nd, 1e-30);
            return -0.5 * nd * std::log(var) + (lam - 1.0) * sum_lny;
        };

        const double lmin = request.option_double("lambda_min", -3.0);
        const double lmax = request.option_double("lambda_max", 3.0);

        constexpr int kGrid = 121;
        std::vector<double> gx(kGrid), gy(kGrid);
        double best_g = 0.0, best_ll = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < kGrid; ++i) {
            const double lam = lmin + (lmax - lmin) * static_cast<double>(i) / static_cast<double>(kGrid - 1);
            const double ll = profile_ll(lam);
            gx[static_cast<std::size_t>(i)] = lam;
            gy[static_cast<std::size_t>(i)] = ll;
            if (ll > best_ll) {
                best_ll = ll;
                best_g = lam;
            }
        }
        const double step = (lmax - lmin) / static_cast<double>(kGrid - 1);
        const auto opt = st::math::minimize_1d([&](double lam) { return -profile_ll(lam); },
                                               std::max(lmin, best_g - step),
                                               std::min(lmax, best_g + step),
                                               1e-7, 200);
        const double lambda_opt = opt.x[0];
        const double ll_opt = -opt.fval;
        const double ll_crit = ll_opt - 0.5 * st::math::chi2_quantile(0.95, 1.0);

        double ci_lo = lmin, ci_hi = lmax;
        for (int i = 0; i < kGrid; ++i) {
            if (gy[static_cast<std::size_t>(i)] >= ll_crit) { ci_lo = gx[static_cast<std::size_t>(i)]; break; }
        }
        for (int i = kGrid - 1; i >= 0; --i) {
            if (gy[static_cast<std::size_t>(i)] >= ll_crit) { ci_hi = gx[static_cast<std::size_t>(i)]; break; }
        }

        std::vector<double> y_trans(n);
        for (std::size_t i = 0; i < n; ++i) y_trans[i] = boxcox_transform(ys[i], lambda_opt);
        const auto s_orig = st::math::compute_summary_stats(col.values);
        const auto s_trans = st::math::compute_summary_stats(y_trans);
        const auto sw_orig = shapiro_wilk_test(col.values);
        const auto sw_trans = shapiro_wilk_test(y_trans);

        out.scalars["lambda"] = lambda_opt;
        out.scalars["ll_max"] = ll_opt;
        out.scalars["ci_lower"] = ci_lo;
        out.scalars["ci_upper"] = ci_hi;
        out.scalars["shift"] = shift;
        out.scalars["skew_before"] = s_orig.skewness;
        out.scalars["skew_after"] = s_trans.skewness;

        if (request.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Box-Cox Transformation Summary";
            t.headers = {"Metric", "Value"};
            t.rows = {
                {"Optimal lambda", lambda_opt},
                {"95% Profile CI lower", ci_lo},
                {"95% Profile CI upper", ci_hi},
                {"Max profile log-likelihood", ll_opt},
                {"Shift (c)", shift},
                {"Skewness (original)", s_orig.skewness},
                {"Skewness (transformed)", s_trans.skewness},
                {"Shapiro-Wilk p (original)", sw_orig.valid ? CellValue{sw_orig.p_value} : CellValue{std::monostate{}}},
                {"Shapiro-Wilk p (transformed)", sw_trans.valid ? CellValue{sw_trans.p_value} : CellValue{std::monostate{}}}
            };
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("profile_plot")) {
            PlotSpec p;
            p.key = "profile_plot";
            p.title = "Box-Cox Profile Log-Likelihood - " + col.name;
            p.kind = PlotKind::Line;
            p.x_label = "Lambda";
            p.y_label = "Profile Log-Likelihood";
            PlotSeries s;
            s.name = "Log-Likelihood";
            s.kind = PlotKind::Line;
            s.x = gx;
            s.y = gy;
            s.show_markers = false;
            s.show_line = true;
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({false, lambda_opt, "MLE lambda", "#DC2626", "dash"});
            p.ref_lines.push_back({true, ll_crit, "95% CI cutoff", "#16A34A", "dot"});
            out.plots.push_back(std::move(p));
        }

        const auto* orig_col = databook.resolve_column(col.name);
        const std::size_t total = orig_col ? orig_col->size() : n;
        std::vector<double> save_vals(total, std::numeric_limits<double>::quiet_NaN());
        for (std::size_t i = 0; i < n; ++i) {
            if (col.row_indices[i] < total) save_vals[col.row_indices[i]] = y_trans[i];
        }
        out.saveable_columns.push_back({"transformed", st::model::Column::make_numeric("BOXCOX_" + col.name, std::move(save_vals))});

        out.analysis_summary = "Optimal lambda = " + fmt_num(lambda_opt, 4) + " (95% CI: [" +
                               fmt_num(ci_lo, 3) + ", " + fmt_num(ci_hi, 3) + "]), skewness: " +
                               fmt_num(s_orig.skewness, 3) + " -> " + fmt_num(s_trans.skewness, 3) + ".";
        return out;
    }
};

// =============================================================================
//  23. POWERTRANS — Power / Yeo-Johnson Transformations Comparison
// =============================================================================
class PowerTransProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "POWERTRANS",
            "Power Transformations",
            "Describe/Numeric Data/Power Transformations",
            "Describe",
            "Compares Identity, Square Root, Natural Log, Reciprocal, Square, Cube Root, Box-Cox, and Yeo-Johnson transformations using skewness and Shapiro-Wilk normality.",
            "Power Transformations.md",
            {"power", "yeo-johnson", "log", "sqrt", "skewness", "normality"},
            {"POWERTRANSFORM", "YEOJOHNSON"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Numeric column to transform", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"comparison", "Transformation Comparison", OutputKind::Table, true, {}},
            {"skew_plot", "Absolute Skewness Comparison", OutputKind::Plot, true, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        return {
            {"best_transformed", "Best transformed column", "POWER_BEST", "Transformation with highest Shapiro-Wilk p-value"}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto& col = *data_res;
        const std::size_t n = col.values.size();
        if (n < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 3 observations required");
        }

        const double min_v = *std::min_element(col.values.begin(), col.values.end());
        const bool all_pos = (min_v > 0.0);
        const bool all_nonneg = (min_v >= 0.0);

        struct TransRow {
            std::string name;
            std::vector<double> vals;
            double skew{0.0};
            double stnd_skew{0.0};
            double kurt{0.0};
            double sw_w{0.0};
            double sw_p{0.0};
            bool sw_valid{false};
        };

        auto evaluate = [&](const std::string& label, std::vector<double> tv) -> TransRow {
            TransRow tr;
            tr.name = label;
            const auto s = st::math::compute_summary_stats(tv);
            tr.skew = s.skewness;
            tr.stnd_skew = s.stnd_skewness;
            tr.kurt = s.kurtosis;
            const auto sw = shapiro_wilk_test(tv);
            tr.sw_w = sw.stat;
            tr.sw_p = sw.p_value;
            tr.sw_valid = sw.valid;
            tr.vals = std::move(tv);
            return tr;
        };

        std::vector<TransRow> results;
        results.push_back(evaluate("Identity (x)", col.values));

        if (all_nonneg) {
            std::vector<double> v(n);
            for (std::size_t i = 0; i < n; ++i) v[i] = std::sqrt(col.values[i]);
            results.push_back(evaluate("Square Root (sqrt(x))", std::move(v)));
        }
        if (all_pos) {
            std::vector<double> vl(n), vr(n);
            for (std::size_t i = 0; i < n; ++i) {
                vl[i] = std::log(col.values[i]);
                vr[i] = -1.0 / col.values[i];
            }
            results.push_back(evaluate("Log (ln(x))", std::move(vl)));
            results.push_back(evaluate("Reciprocal (-1/x)", std::move(vr)));
        }
        {
            std::vector<double> vs(n), vc(n);
            for (std::size_t i = 0; i < n; ++i) {
                vs[i] = col.values[i] * col.values[i];
                vc[i] = std::cbrt(col.values[i]);
            }
            results.push_back(evaluate("Cube Root (x^(1/3))", std::move(vc)));
            results.push_back(evaluate("Square (x^2)", std::move(vs)));
        }

        // Optimal Yeo-Johnson
        const auto yj_opt = st::math::minimize_1d([&](double lam) {
            return -yeojohnson_profile_ll(col.values, lam);
        }, -3.0, 3.0, 1e-6, 150);
        const double yj_lam = yj_opt.x[0];
        {
            std::vector<double> vy(n);
            for (std::size_t i = 0; i < n; ++i) vy[i] = yeojohnson_transform(col.values[i], yj_lam);
            results.push_back(evaluate("Yeo-Johnson (lam=" + fmt_num(yj_lam, 3) + ")", std::move(vy)));
        }

        std::size_t best_idx = 0;
        double best_score = -1.0;
        for (std::size_t i = 0; i < results.size(); ++i) {
            const double score = results[i].sw_valid ? results[i].sw_p : -std::abs(results[i].skew);
            if (score > best_score) {
                best_score = score;
                best_idx = i;
            }
        }

        ProcedureOutput out;
        out.procedure_id = "POWERTRANS";
        out.title = "Power Transformations - " + col.name;
        out.scalars["yeojohnson_lambda"] = yj_lam;
        out.scalars["best_skewness"] = results[best_idx].skew;
        if (results[best_idx].sw_valid) {
            out.scalars["best_shapiro_w"] = results[best_idx].sw_w;
            out.scalars["best_shapiro_pvalue"] = results[best_idx].sw_p;
        }

        if (request.output_enabled("comparison")) {
            TableOutput t;
            t.key = "comparison";
            t.title = "Comparison of Power Transformations";
            t.headers = {"Transformation", "Skewness", "Stnd. Skewness", "Excess Kurtosis", "Shapiro-Wilk W", "Shapiro-Wilk p"};
            for (const auto& tr : results) {
                t.rows.push_back({
                    tr.name, tr.skew, tr.stnd_skew, tr.kurt,
                    tr.sw_valid ? CellValue{tr.sw_w} : CellValue{std::monostate{}},
                    tr.sw_valid ? CellValue{tr.sw_p} : CellValue{std::monostate{}}
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("skew_plot")) {
            PlotSpec p;
            p.key = "skew_plot";
            p.title = "Absolute Skewness by Transformation";
            p.kind = PlotKind::Bar;
            p.x_label = "Transformation";
            p.y_label = "|Skewness|";
            PlotSeries s;
            s.name = "|Skewness|";
            s.kind = PlotKind::Bar;
            for (std::size_t i = 0; i < results.size(); ++i) {
                s.x.push_back(static_cast<double>(i));
                s.y.push_back(std::abs(results[i].skew));
                s.labels.push_back(results[i].name);
            }
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        const auto* orig_col = databook.resolve_column(col.name);
        const std::size_t total = orig_col ? orig_col->size() : n;
        std::vector<double> best_col(total, std::numeric_limits<double>::quiet_NaN());
        for (std::size_t i = 0; i < n; ++i) {
            if (col.row_indices[i] < total) best_col[col.row_indices[i]] = results[best_idx].vals[i];
        }
        out.saveable_columns.push_back({"best_transformed", st::model::Column::make_numeric("TRANS_" + col.name, std::move(best_col))});

        out.analysis_summary = "Recommended transformation: " + results[best_idx].name +
                               " (skew = " + fmt_num(results[best_idx].skew, 3) + ").";
        return out;
    }
};

}  // namespace

void register_calc_describe_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<ProbDistProcedure>());
    registry.register_procedure(std::make_shared<SampDistProcedure>());
    registry.register_procedure(std::make_shared<SixSigmaProcedure>());
    registry.register_procedure(std::make_shared<BoxCoxProcedure>());
    registry.register_procedure(std::make_shared<PowerTransProcedure>());
}

}  // namespace st::proc
