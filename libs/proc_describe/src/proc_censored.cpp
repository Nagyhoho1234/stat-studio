// =============================================================================
//  proc_censored.cpp — CENSORED, CENSOREDONEVAR
// =============================================================================

#include "describe_censfit.hpp"
#include "describe_fitpanes.hpp"
#include "describe_gof.hpp"
#include "describe_gofpane.hpp"

#include "st/engine/registry.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <tuple>

namespace st::proc {

using namespace st::engine;
using namespace st::proc::detail;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// =============================================================================
//  14. CENSORED — Censored MLE Distribution Fitting
// =============================================================================
constexpr const char* kCensorDescription =
    "0 = uncensored, 1 = right-censored, -1 = left-censored (see the CensorCoding option)";

std::string left_out_note(std::size_t count) {
    return "Rows omitted because of missing values: " + std::to_string(count);
}

std::vector<OptionSpec> censored_fit_options() {
    return {
        {"threshold", "Lower threshold", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
         "Blank = 0, or estimated for a distribution with a threshold parameter (Pareto: minimum, blank = 1)"},
        {"upper_threshold", "Upper threshold", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Beta (4-parameter); Johnson SB, blank = estimated"}};
}

CensFitSettings read_fit_settings(const ProcedureRequest& request) {
    CensFitSettings s;
    s.threshold = optional_double(request, "threshold");
    s.upper_threshold = optional_double(request, "upper_threshold");
    s.trials = optional_double(request, "trials");
    s.population = optional_double(request, "population");
    return s;
}

std::string param_text(const DistributionFit& f) {
    std::string t;
    for (std::size_t i = 0; i < f.params.size(); ++i) t += (i ? ", " : "") + f.param_names[i] + " = " + fmt_num(f.params[i]);
    if (f.threshold != 0.0) t += ", lower threshold = " + fmt_num(f.threshold);
    return t;
}

// Finite end points of all observations.
std::pair<double, double> data_range(const std::vector<CensoredObs>& obs) {
    double lo = kInf, hi = -kInf;
    for (const auto& o : obs) {
        for (double e : {o.lo, o.hi}) {
            if (!std::isfinite(e)) continue;
            lo = std::min(lo, e);
            hi = std::max(hi, e);
        }
    }
    return {lo, hi};
}

// Uncensored values with the modified Kaplan-Meier probabilities of the specification (c = 0.3175).
std::pair<std::vector<double>, std::vector<double>> plotting_positions(const std::vector<CensoredObs>& obs) {
    struct Item { double x; int code; };  // -1 left-, 0 un-, 1 right-censored
    std::vector<Item> v;
    double left_max = -kInf;
    for (const auto& o : obs) {
        v.push_back({o.left() ? o.hi : o.lo, o.exact() ? 0 : o.left() ? -1 : 1});
        if (o.left()) left_max = std::max(left_max, o.hi);
    }
    // Ties: a left-censored value lies below, a right-censored value above the uncensored one.
    std::sort(v.begin(), v.end(), [](const Item& a, const Item& b) { return a.x != b.x ? a.x < b.x : a.code < b.code; });
    constexpr double c = 0.3175;
    const std::size_t m = v.size();
    const double n = static_cast<double>(m), front = (n - c + 1.0) / (n - 2.0 * c + 1.0);
    std::vector<double> up(m), down(m);
    double prod = 1.0;
    for (std::size_t i = 0; i < m; ++i) {
        const double j = static_cast<double>(i + 1);
        if (v[i].code != 1) prod *= (n - j - c + 1.0) / (n - j - c + 2.0);
        up[i] = 1.0 - front * prod;
    }
    prod = 1.0;
    for (std::size_t i = m; i-- > 0;) {
        const double j = static_cast<double>(i + 1);
        if (v[i].code != -1) prod *= (j - c) / (j - c + 1.0);
        down[i] = front * prod;
    }
    std::pair<std::vector<double>, std::vector<double>> out;
    for (std::size_t i = 0; i < m; ++i) {
        if (v[i].code != 0) continue;
        out.first.push_back(v[i].x);
        out.second.push_back(v[i].x > left_max ? up[i] : down[i]);
    }
    return out;
}

class CensoredProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CENSORED",
            "Distribution Fitting (Censored Data)",
            "Describe/Distribution Fitting/Fitting Censored Data",
            "Describe",
            "Maximum likelihood fitting of 50 distributions to left- and right-censored data, with goodness-of-fit tests, a comparison of alternative distributions, tail areas and critical values.",
            "Distribution Fitting (Censored Data).md",
            {"censored", "mle", "survival", "weibull", "reliability"},
            {"CENSOREDFIT"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Observed times / values", InputKind::NumericColumn, true, "Observed or censoring value", ""},
            {"Censor", "Censoring indicator (0, 1 or -1)", InputKind::NumericColumn, false, kCensorDescription, ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        std::vector<std::string> choices = {"Weibull", "Lognormal", "Normal", "Exponential"};
        for (auto& k : censored_distribution_keys(true)) {
            if (std::find(choices.begin(), choices.end(), k) == choices.end()) choices.push_back(std::move(k));
        }
        std::vector<OptionSpec> o = {
            {"distribution", "Distribution", OptionKind::Enum, "Weibull", 0.0, 0.0, false, std::move(choices), "Parametric model"},
            censor_coding_option(),
            {"also_fit", "Other distributions to fit", OptionKind::String, "", 0.0, 0.0, false, {},
             "Up to 4 more distributions, separated by commas, shown next to the first one"}};
        append(o, censored_fit_options());
        append(o, std::vector<OptionSpec>{
            {"trials", "Trials", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Binomial: number of trials. Hypergeometric: sample size. (Zero-Inflated) Negative Binomial: k; blank = estimated"},
            {"population", "Population size", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Hypergeometric; blank = estimated"},
            {"censoring_type", "Type of censoring", OptionKind::Enum, "Random", 0.0, 0.0, false, {"Random", "TypeI", "TypeII"},
             "For the goodness-of-fit tests. TypeI = time-censored, TypeII = stopped after a number of failures; both need equal censored values"},
            {"specific_pvalues", "Calculate distribution-specific P-values", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Goodness-of-Fit Tests: compare with tables made for the fitted distribution, where they exist"},
            {"gof_simulations", "Simulated samples for P-values", OptionKind::Int, 0, 0.0, 10000.0, true, {},
             "Parametric bootstrap that allows for estimated parameters; 0 = none, 1000 is a usual choice"},
            {"seed", "Random seed", OptionKind::Int, 12345, 1.0, 2147483647.0, true, {}, "Seed of the simulation"},
            {"compare", "Distributions to compare", OptionKind::Enum, "Common", 0.0, 0.0, false,
             {"Common", "AllContinuous", "LocationScale", "Threshold", "Selected"}, "Collection in the Comparison of Alternative Distributions"},
            {"sort_by", "Sort comparison by", OptionKind::Enum, "KS", 0.0, 0.0, false, {"KS", "LogLikelihood", "AIC", "BIC"}, "Best first"}});
        append(o, distribution_pane_options());
        return o;
    }

    std::vector<OutputPaneSpec> outputs() const override {
        std::vector<OutputPaneSpec> o = {
            {"parameters", "Censored MLE Parameters", OutputKind::Table, true, {}},
            {"percentiles", "Estimated Quantiles", OutputKind::Table, true, {}},
            {"survival_plot", "Fitted Survival Function", OutputKind::Plot, true, {}},
            {"fitted", "All Fitted Distributions", OutputKind::Table, true, {}},
            {"goodness_of_fit", "Goodness-of-Fit Tests", OutputKind::Table, true, {}},
            {"chi_squared", "Chi-Squared Goodness-of-Fit Test", OutputKind::Table, false, {}},
            {"comparison", "Comparison of Alternative Distributions", OutputKind::Table, true, {}},
            {"histogram", "Frequency Histogram", OutputKind::Plot, false, {}},
            {"quantile_plot", "Quantile Plot", OutputKind::Plot, false, {}},
            {"qq_plot", "Quantile-Quantile Plot", OutputKind::Plot, false, {}}};
        append(o, distribution_panes());
        return o;
    }

    std::vector<SaveItemSpec> save_items() const override { return distribution_save_items(); }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto sample = extract_censored(databook, request, request.input_str("Data"), request.input_str("Censor"));
        if (!sample) return sample.error();
        const CensFitSettings settings = read_fit_settings(request);
        std::vector<std::string> keys = {request.option_str("distribution", "Weibull")};
        for (const auto& k : split_column_list(request.option_str("also_fit"))) keys.push_back(k);
        if (keys.size() > 5) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "also_fit: at most 4 more distributions");
        std::vector<DistributionFit> fits;
        for (const auto& k : keys) {
            auto r = fit_censored_distribution(k, sample->obs, settings, job);
            if (!r) return r.error();
            fits.push_back(std::move(*r));
        }
        const DistributionFit* const fit = &fits.front();
        const std::string label = fit->label;
        const auto [x_min, x_max] = data_range(sample->obs);
        const auto panes = read_pane_settings(request, x_min, x_max);
        if (!panes) return panes.error();

        const double nd = static_cast<double>(sample->obs.size());
        const double ll = fit->log_likelihood;
        const double k = static_cast<double>(fit->estimated);
        const double aic = 2.0 * k - 2.0 * ll;
        const double bic = k * std::log(nd) - 2.0 * ll;

        ProcedureOutput out;
        out.procedure_id = "CENSORED";
        out.title = "Censored MLE Fit (" + label + ") - " + sample->name;
        out.scalars["log_likelihood"] = ll;
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        out.scalars["events"] = static_cast<double>(sample->n_exact);
        out.scalars["censored"] = static_cast<double>(sample->n_left + sample->n_right);
        for (std::size_t j = 0; j < fit->params.size(); ++j) {
            out.scalars[scalar_key(fit->param_names[j])] = fit->params[j];
        }

        if (request.output_enabled("parameters")) {
            TableOutput t;
            t.key = "parameters";
            t.title = "Maximum Likelihood Estimates (" + label + ")";
            t.headers = {"Parameter", "Estimate"};
            for (std::size_t j = 0; j < fit->params.size(); ++j) {
                t.rows.push_back({fit->param_names[j], fit->params[j]});
            }
            if (fit->threshold != 0.0) t.rows.push_back({"Lower threshold (specified)", fit->threshold});
            t.rows.push_back({"Total observations", static_cast<std::int64_t>(sample->obs.size())});
            t.rows.push_back({"Uncensored", static_cast<std::int64_t>(sample->n_exact)});
            t.rows.push_back({"Left-censored", static_cast<std::int64_t>(sample->n_left)});
            t.rows.push_back({"Right-censored", static_cast<std::int64_t>(sample->n_right)});
            t.rows.push_back({"Log-Likelihood", ll});
            t.rows.push_back({"AIC", aic});
            t.rows.push_back({"BIC", bic});
            if (sample->missing_count > 0) t.footnotes.push_back(left_out_note(sample->missing_count));
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("percentiles")) {
            TableOutput t;
            t.key = "percentiles";
            t.title = "Estimated Distribution Quantiles";
            t.headers = {"Percent", "Quantile"};
            for (double pct : {1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0}) {
                t.rows.push_back({pct, num_cell(fit->f.quantile(pct / 100.0))});
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("survival_plot")) {
            PlotSpec p;
            p.key = "survival_plot";
            p.title = "Fitted Survival Function S(t) - " + label;
            p.kind = PlotKind::Line;
            p.x_label = sample->name;
            p.y_label = "Survival Probability S(t)";
            const std::string key = fit->info->key;
            const bool positive = key == "Weibull" || key == "Lognormal" || key == "Exponential";
            const double from = positive ? 0.5 * x_min : x_min;
            const double to = x_max + 0.15 * (x_max - from);
            for (std::size_t j = 0; j < fits.size(); ++j) {
                std::vector<double> xs, ys;
                for (int i = 0; i < 100; ++i) {
                    xs.push_back(from + (to - from) * static_cast<double>(i) / 99.0);
                    ys.push_back(fits[j].f.sf(xs.back()));
                }
                p.series.push_back(curve(fits[j].label, std::move(xs), std::move(ys), palette_color(j)));
            }
            out.plots.push_back(std::move(p));
        }

        if (fits.size() > 1 && request.output_enabled("fitted")) {
            TableOutput t;
            t.key = "fitted";
            t.title = "Fitted Distributions";
            t.headers = {"Distribution", "Parameters", "Log-Likelihood", "AIC", "BIC"};
            for (const auto& f : fits) {
                const double m = static_cast<double>(f.estimated), d = -2.0 * f.log_likelihood;
                t.rows.push_back({f.label, param_text(f), f.log_likelihood, d + 2.0 * m, d + m * std::log(nd)});
            }
            out.tables.push_back(std::move(t));
        }
        const auto gof = add_goodness_of_fit(out, request, sample->obs, sample->name, fits, keys, settings, censor_type(request), job);
        if (!gof) return gof.error();
        if (request.output_enabled("chi_squared", false)) {
            for (std::size_t j = 0; j < fits.size(); ++j) {
                out.tables.push_back(chi2_table(censored_chi2(sample->obs, fits[j], std::floor(nd / 5.0)), "Chi-Squared Goodness-of-Fit Test: " + fits[j].label,
                                                j == 0 ? "chi_squared" : "chi_squared_" + std::to_string(j + 1)));
                out.tables.back().footnotes.push_back("Classes that contain censored values are combined with all classes beyond them.");
            }
        }
        if (request.output_enabled("comparison")) add_comparison(out, request, *sample, keys, settings, job);

        std::vector<NamedDist> named;
        for (const auto& f : fits) named.push_back({f.label, f.f, f.info->discrete});
        add_distribution_panes(out, request, *panes, named, sample->name);
        if (request.output_enabled("histogram", false)) out.plots.push_back(histogram(*sample, named));
        const auto [px, pp] = plotting_positions(sample->obs);
        if (request.output_enabled("quantile_plot", false)) {
            std::vector<double> ends = {x_min, x_max};
            auto p = quantile_plot(ends, named, sample->name);
            p.series.front().x = px;
            p.series.front().y = pp;
            out.plots.push_back(std::move(p));
        }
        if (request.output_enabled("qq_plot", false)) out.plots.push_back(quantile_quantile_plot(px, pp, named.front(), sample->name));

        out.analysis_summary = "Fitted censored " + label + " (n=" + std::to_string(sample->obs.size()) +
                               ", uncensored=" + std::to_string(sample->n_exact) + ", LL=" + fmt_num(ll) + ").";
        return out;
    }

private:
    static CensorType censor_type(const ProcedureRequest& request) {
        const std::string t = to_lower_ascii(request.option_str("censoring_type", "Random"));
        return t == "typei" ? CensorType::TypeI : t == "typeii" ? CensorType::TypeII : CensorType::Random;
    }

    static void add_comparison(ProcedureOutput& out, const ProcedureRequest& request, const CensoredSample& sample,
                               const std::vector<std::string>& chosen, const CensFitSettings& settings, const st::core::JobContext& job) {
        const std::string which = request.option_str("compare", "Common");
        std::vector<std::string> keys;
        for (const auto& k : chosen) keys.push_back(find_dist_info(k) ? std::string(find_dist_info(k)->key) : std::string("Pareto2"));
        std::vector<std::string> more;
        if (which == "Common") {
            more = {"Weibull", "Normal", "Logistic", "Laplace", "SmallestExtremeValue", "ExtremeValue", "Gamma", "Loglogistic", "Lognormal",
                    "Uniform", "Exponential", "Pareto"};
        } else if (which == "AllContinuous") {
            more = censored_distribution_keys(false);
        } else if (which == "LocationScale") {
            more = {"Cauchy", "Laplace", "ExtremeValue", "Logistic", "Normal", "SmallestExtremeValue"};
        } else if (which == "Threshold") {
            more = {"Exponential2", "Gamma3", "HalfNormal", "Loglogistic3", "Lognormal3", "Maxwell", "Pareto2", "Rayleigh", "Weibull3"};
        }
        for (auto& k : more) {
            if (std::find(keys.begin(), keys.end(), k) == keys.end()) keys.push_back(std::move(k));
        }
        struct Line { std::string label; int m; double ll, aic, bic, d, v; };
        std::vector<Line> lines;
        TableOutput t;
        t.key = "comparison";
        std::string skipped;
        const double n = static_cast<double>(sample.obs.size());
        const CensorType type = censor_type(request);
        for (const auto& k : keys) {
            job.throw_if_cancelled();
            const auto r = fit_censored_distribution(k, sample.obs, settings, job);
            if (!r) {
                skipped += (skipped.empty() ? "" : ", ") + k;
                continue;
            }
            const auto g = r->info->discrete ? GofValues{{kNaN, kNaN, kNaN, kNaN, kNaN, kNaN, kNaN}, 0.0} : gof_values(sample.obs, r->f, type);
            const double d = -2.0 * r->log_likelihood;
            lines.push_back({r->label, r->estimated, r->log_likelihood, d + 2.0 * r->estimated, d + r->estimated * std::log(n), g.s.d, g.s.v});
        }
        const std::string by = request.option_str("sort_by", "KS");
        const auto value = [&](const Line& l) {
            const double v = by == "LogLikelihood" ? -l.ll : by == "AIC" ? l.aic : by == "BIC" ? l.bic : l.d;
            return std::isnan(v) ? kInf : v;
        };
        std::stable_sort(lines.begin(), lines.end(), [&](const Line& a, const Line& b) { return value(a) < value(b); });
        t.title = "Comparison of Alternative Distributions (sorted by " + std::string(by == "KS" ? "KS D" : by) + ")";
        t.headers = {"Distribution", "Est. Parameters", "Log-Likelihood", "AIC", "BIC", "KS D", "Kuiper V"};
        for (const auto& l : lines) {
            t.rows.push_back({l.label, static_cast<std::int64_t>(l.m), l.ll, l.aic, l.bic, num_cell(l.d), num_cell(l.v)});
        }
        if (!skipped.empty()) t.footnotes.push_back("Could not be fitted to these data: " + skipped + ".");
        out.tables.push_back(std::move(t));
    }

    static PlotSpec histogram(const CensoredSample& sample, const std::vector<NamedDist>& dists) {
        std::vector<double> v;
        for (const auto& o : sample.obs) v.push_back(o.left() ? o.hi : o.lo);
        const auto h = st::math::compute_histogram(v, 0);
        PlotSpec p;
        p.key = "histogram";
        p.title = "Frequency Histogram (censored values at their limits) - " + sample.name;
        p.kind = PlotKind::Histogram;
        p.x_label = sample.name;
        p.y_label = "Frequency";
        PlotSeries hs;
        hs.name = "Histogram";
        hs.kind = PlotKind::Histogram;
        hs.x = h.midpoints;
        for (auto c : h.counts) hs.y.push_back(static_cast<double>(c));
        hs.lower.assign(h.edges.begin(), h.edges.end() - 1);
        hs.upper.assign(h.edges.begin() + 1, h.edges.end());
        hs.color = "#94A3B8";
        p.series.push_back(std::move(hs));
        const double area = static_cast<double>(v.size()) * h.bin_width;
        for (std::size_t j = 0; j < dists.size(); ++j) {
            if (dists[j].discrete) continue;
            std::vector<double> xs, ys;
            for (int i = 0; i <= 120; ++i) {
                xs.push_back(h.edges.front() + (h.edges.back() - h.edges.front()) * i / 120.0);
                const double y = area * dists[j].f.pdf(xs.back());
                ys.push_back(std::isfinite(y) ? y : kNaN);
            }
            p.series.push_back(curve(dists[j].label, std::move(xs), std::move(ys), palette_color(j)));
        }
        return p;
    }
};

// =============================================================================
//  15. CENSOREDONEVAR — Arbitrarily Censored: Kaplan-Meier / Turnbull Summary
// =============================================================================
// Kaplan-Meier-Turnbull estimate as pieces of probability: jumps (a == b) and ranges over which it is spread evenly.
struct KmtEstimate {
    struct Piece {
        double a, b, mass;
        bool beyond{false};  // lies somewhere above a
    };
    std::vector<Piece> pieces;
    bool converged{true};

    [[nodiscard]] double cdf(double x, bool before_jump = false) const {
        double s = 0.0;
        for (const auto& p : pieces) {
            if (p.a == p.b) s += (before_jump ? p.b < x : p.b <= x) ? p.mass : 0.0;
            else s += p.mass * std::clamp((x - p.a) / (p.b - p.a), 0.0, 1.0);
        }
        return std::min(1.0, s);
    }
    // Probability known to lie at or below x.
    [[nodiscard]] double known_cdf(double x, bool before_jump = false) const {
        KmtEstimate k = *this;
        std::erase_if(k.pieces, [](const Piece& p) { return p.beyond; });
        return k.cdf(x, before_jump);
    }
    [[nodiscard]] double quantile(double q) const {
        double s = 0.0;
        for (const auto& p : pieces) {
            if (s + p.mass >= q - 1e-12) return p.a + (p.b - p.a) * std::clamp((q - s) / p.mass, 0.0, 1.0);
            s += p.mass;
        }
        return pieces.empty() ? kNaN : pieces.back().b;
    }
    [[nodiscard]] double mean() const {
        double m = 0.0;
        for (const auto& p : pieces) m += p.mass * 0.5 * (p.a + p.b);
        return m;
    }
    [[nodiscard]] double sd() const {
        const double m = mean();
        double v = 0.0;
        for (const auto& p : pieces) {
            const double d = 0.5 * (p.a + p.b) - m, w = p.b - p.a;
            v += p.mass * (d * d + w * w / 12.0);
        }
        return std::sqrt(v);
    }
};

// Probability beyond the largest right-censored value is placed at that value. Probability below the smallest
// left-censored value is placed at it (Efron) or spread between the lower threshold and that value.
KmtEstimate kmt_estimate(const std::vector<CensoredObs>& obs, bool efron, double lower_threshold, const st::core::JobContext& job) {
    const auto t = turnbull_estimate(obs, job);
    job.throw_if_cancelled();
    KmtEstimate e;
    e.converged = t.converged;
    for (std::size_t j = 0; j < t.mass.size(); ++j) {
        if (t.mass[j] < 1e-7) continue;
        double a = t.lower[j], b = t.upper[j];
        const bool beyond = std::isinf(b);
        if (beyond) b = a;
        if (std::isinf(a)) a = efron || !(lower_threshold < b) ? b : lower_threshold;
        e.pieces.push_back({a, b, t.mass[j], beyond});
    }
    return e;
}

std::pair<double, double> percentile_limits(std::vector<double> v, double conf) {
    std::erase_if(v, [](double x) { return !std::isfinite(x); });
    if (v.size() < 20) return {kNaN, kNaN};
    std::sort(v.begin(), v.end());
    return {st::math::percentile_sorted(v, 50.0 * (1.0 - conf)), st::math::percentile_sorted(v, 50.0 * (1.0 + conf))};
}

class CensoredOneVarProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CENSOREDONEVAR",
            "Distribution Fitting (Arbitrarily Censored)",
            "Describe/Distribution Fitting/Arbitrarily Censored Data",
            "Describe",
            "Nonparametric survival/CDF estimation (Kaplan-Meier with Greenwood standard errors for right-censored data, Turnbull for interval- or left-censored data), plus Weibull, Lognormal and any of 33 other maximum likelihood fits with bootstrap confidence limits.",
            "Distribution Fitting (Arbitrarily Censored Data).md",
            {"kaplan-meier", "turnbull", "interval-censored", "survival", "cdf"},
            {"KAPLANMEIER", "INTERVALCENSORED"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Lower limit / exact value", InputKind::NumericColumn, true,
             "Exact value or lower limit (blank = left-censored at Upper)", ""},
            {"Upper", "Upper limit (optional)", InputKind::NumericColumn, false,
             "Upper limit: equal to the lower limit if exact, blank if right-censored", ""},
            {"Censor", "Censoring indicator (0, 1 or -1)", InputKind::NumericColumn, false,
             std::string("Used instead of Upper. ") + kCensorDescription, ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        std::vector<std::string> choices = {"None"};
        append(choices, censored_distribution_keys(false));
        std::vector<OptionSpec> o = {
            censor_coding_option(),
            {"distribution", "Assumed distribution", OptionKind::Enum, "None", 0.0, 0.0, false, std::move(choices),
             "Distribution fitted in addition to the nonparametric estimate"}};
        append(o, censored_fit_options());
        append(o, std::vector<OptionSpec>{
            {"efron_correction", "Apply Efron bias correction", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Probability below the smallest left-censored value: placed at that value (on) or spread evenly from the lower threshold (off)"},
            {"bootstrap", "Bootstrap confidence limits", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Percentile limits for the parameters, the distribution properties and the nonparametric estimate"},
            {"bootstrap_samples", "Number of bootstrap subsamples", OptionKind::Int, 1000, 100.0, 20000.0, true, {}, ""},
            {"confidence_level", "Confidence level (%)", OptionKind::Double, nullptr, 50.0, 99.99, true, {}, "Blank = system preference"},
            {"seed", "Random seed", OptionKind::Int, 12345, 1.0, 2147483647.0, true, {}, "Seed of the bootstrap"},
            {"shade_lower", "Shade from", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Fitted distribution plot; blank = no lower limit"},
            {"shade_upper", "Shade to", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "Fitted distribution plot; blank = no upper limit"}});
        append(o, distribution_pane_options());
        return o;
    }

    std::vector<SaveItemSpec> save_items() const override {
        auto s = distribution_save_items();
        append(s, std::vector<SaveItemSpec>{
            {"kmt_critical", "KMT critical values", "KMTCRIT", "Critical values of the nonparametric estimate at each P"},
            {"kmt_x", "KMT locations", "KMTX", "Locations of the nonparametric estimate"},
            {"kmt_cdf", "KMT CDF", "KMTCDF", "Nonparametric cumulative distribution"},
            {"kmt_survival", "KMT survival", "KMTSURV", "Nonparametric survival function"}});
        return s;
    }

    std::vector<OutputPaneSpec> outputs() const override {
        std::vector<OutputPaneSpec> o = {
            {"km_table", "Nonparametric Survival Table", OutputKind::Table, true, {}},
            {"fits", "Weibull & Lognormal Fits", OutputKind::Table, true, {}},
            {"km_plot", "Nonparametric Survival Curve", OutputKind::Plot, true, {}},
            {"nonparametric", "Kaplan-Meier-Turnbull Estimates", OutputKind::Table, true, {}},
            {"kmt_statistics", "Nonparametric Mean and Standard Deviation", OutputKind::Table, true, {}},
            {"fitted_distribution", "Fitted Distribution", OutputKind::Table, true, {}},
            {"observations_plot", "Scatterplot of the Observations", OutputKind::Plot, false, {}},
            {"distribution_plot", "Fitted Distribution Plot", OutputKind::Plot, false, {}},
            {"box_plot", "Box-and-Whisker Plot", OutputKind::Plot, false, {}},
            {"qq_plot", "Quantile-Quantile Plot", OutputKind::Plot, false, {}},
            {"cdf_plot", "Cumulative Distribution", OutputKind::Plot, false, {}},
            {"survival_plot", "Survival Function", OutputKind::Plot, false, {}}};
        append(o, distribution_panes());
        return o;
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto sample_res = extract_censored(databook, request, request.input_str("Data"),
                                                 request.input_str("Censor"), request.input_str("Upper"));
        if (!sample_res) return sample_res.error();
        const auto& sample = *sample_res;
        const auto& obs = sample.obs;
        if (sample.n_right + sample.n_left == obs.size()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "At least 1 uncensored or interval-censored observation is required");
        }

        ProcedureOutput out;
        out.procedure_id = "CENSOREDONEVAR";
        const bool turnbull = sample.n_left + sample.n_interval > 0;
        const std::string method = turnbull ? "Turnbull" : "Kaplan-Meier";
        double surv = 1.0;
        double median = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> plot_t, plot_s;
        auto step_to = [&](double t, double s) {  // horizontal to t, then down
            if (!plot_t.empty()) {
                plot_t.push_back(t);
                plot_s.push_back(plot_s.back());
            }
            plot_t.push_back(t);
            plot_s.push_back(s);
        };

        TableOutput tbl;
        tbl.key = "km_table";
        tbl.title = method + " Survival & CDF Table";
        if (turnbull) {
            const auto est = turnbull_estimate(obs, job);
            if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
            if (!est.converged) {
                out.warnings.push_back("The Turnbull iterations did not fully converge; the survival estimates are approximate.");
                out.alert_status = "warning";
            }
            tbl.headers = {"Lower", "Upper", "Probability", "Survival S(Upper)", "CDF F(Upper)"};
            double cdf = 0.0;
            for (std::size_t j = 0; j < est.mass.size(); ++j) {
                if (est.mass[j] < 1e-9) continue;
                if (std::isinf(est.upper[j])) {  // mass beyond the largest right-censored value
                    tbl.rows.push_back({est.lower[j], CellValue{std::monostate{}}, est.mass[j],
                                        CellValue{std::monostate{}}, CellValue{std::monostate{}}});
                    continue;
                }
                cdf = std::min(1.0, cdf + est.mass[j]);
                surv = 1.0 - cdf;
                tbl.rows.push_back({std::isinf(est.lower[j]) ? CellValue{std::monostate{}} : CellValue{est.lower[j]},
                                    est.upper[j], est.mass[j], surv, cdf});
                if (std::isnan(median) && surv <= 0.5 + 1e-9) median = est.upper[j];
                step_to(est.upper[j], surv);
            }
            tbl.footnotes.push_back("Within an interval the location of the probability is not determined by the data; "
                                    "the plot places it at the upper limit.");
        } else {
            std::map<double, std::pair<std::size_t, std::size_t>> at_t;  // (events, censored)
            for (const auto& o : obs) {
                if (o.exact()) ++at_t[o.lo].first;
                else ++at_t[o.lo].second;
            }
            tbl.headers = {"Time", "At Risk", "Events", "Censored", "Survival S(t)", "CDF F(t)", "Greenwood SE"};
            std::size_t n_risk = obs.size();
            double greenwood_sum = 0.0;
            for (const auto& [t, dc] : at_t) {
                const auto [d, c] = dc;
                if (d > 0) {
                    surv *= 1.0 - static_cast<double>(d) / static_cast<double>(n_risk);
                    CellValue se = std::monostate{};  // undefined once S(t) = 0
                    if (n_risk > d) {
                        greenwood_sum += static_cast<double>(d) / (static_cast<double>(n_risk) * static_cast<double>(n_risk - d));
                        se = surv * std::sqrt(greenwood_sum);
                    }
                    tbl.rows.push_back({
                        t, static_cast<std::int64_t>(n_risk), static_cast<std::int64_t>(d),
                        static_cast<std::int64_t>(c), surv, 1.0 - surv, se
                    });
                    step_to(t, surv);
                    if (std::isnan(median) && surv <= 0.5 + 1e-12) median = t;
                }
                n_risk -= (d + c);
            }
        }
        if (sample.missing_count > 0) tbl.footnotes.push_back(left_out_note(sample.missing_count));
        if (!plot_t.empty()) {  // S = 1 up to the first drop
            plot_t.insert(plot_t.begin(), {std::min(0.0, plot_t.front()), plot_t.front()});
            plot_s.insert(plot_s.begin(), {1.0, 1.0});
        }

        TableOutput fits_tbl;
        fits_tbl.key = "fits";
        fits_tbl.title = "Parametric Fits (maximum likelihood)";
        fits_tbl.headers = {"Distribution", "Param 1", "Param 2", "Log-Likelihood", "AIC"};
        for (auto dk : {st::math::DistKind::Weibull, st::math::DistKind::Lognormal}) {
            const auto fit = fit_censored(dk, obs);
            const std::string label = dist_kind_label(dk);
            if (!fit) {
                fits_tbl.footnotes.push_back(label + ": " + fit.error().message + ".");
                continue;
            }
            fits_tbl.rows.push_back({label + " (" + fit->param_names[0] + ", " + fit->param_names[1] + ")",
                                     fit->params[0], fit->params[1], fit->log_likelihood, 4.0 - 2.0 * fit->log_likelihood});
            const std::string prefix = to_lower_ascii(label) + "_";
            out.scalars[prefix + fit->param_names[0]] = fit->params[0];
            out.scalars[prefix + fit->param_names[1]] = fit->params[1];
        }

        out.title = "Arbitrarily Censored / " + method + " Analysis - " + sample.name;
        out.scalars["n"] = static_cast<double>(obs.size());
        out.scalars["n_uncensored"] = static_cast<double>(sample.n_exact);
        out.scalars["n_left"] = static_cast<double>(sample.n_left);
        out.scalars["n_right"] = static_cast<double>(sample.n_right);
        out.scalars["n_interval"] = static_cast<double>(sample.n_interval);
        out.scalars["final_survival"] = surv;
        if (std::isfinite(median)) out.scalars["median_survival"] = median;

        if (request.output_enabled("km_table")) out.tables.push_back(std::move(tbl));
        if (request.output_enabled("fits")) out.tables.push_back(std::move(fits_tbl));
        if (request.output_enabled("km_plot")) {
            PlotSpec p;
            p.key = "km_plot";
            p.title = method + " Survival Curve - " + sample.name;
            p.kind = PlotKind::Line;
            p.x_label = sample.name;
            p.y_label = "Survival Probability S(t)";
            PlotSeries s;
            s.name = method;
            s.kind = PlotKind::Line;
            s.x = plot_t;
            s.y = plot_s;
            s.show_line = true;
            s.show_markers = false;
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        const auto extended = add_extended_panes(out, request, sample, job);
        if (!extended) return extended.error();

        out.analysis_summary = method + " estimate: n = " + std::to_string(obs.size()) + ", final S(t) = " + fmt_num(surv, 4) +
                               (std::isfinite(median) ? (", median = " + fmt_num(median)) : std::string("")) + ".";
        return out;
    }

private:
    // Mean, SD, median, quartiles and interquartile range of a fitted distribution.
    static std::vector<double> properties(const DistributionFit& f) {
        const auto m = distribution_moments(f);
        const double q1 = f.f.quantile(0.25), q3 = f.f.quantile(0.75);
        return {m.mean, m.sd, f.f.quantile(0.5), q1, q3, q3 - q1};
    }

    static st::core::Result<bool> add_extended_panes(ProcedureOutput& out, const ProcedureRequest& request, const CensoredSample& sample,
                                                     const st::core::JobContext& job) {
        const auto& obs = sample.obs;
        const auto [x_min, x_max] = data_range(obs);
        const auto panes = read_pane_settings(request, x_min, x_max);
        if (!panes) return panes.error();
        CensFitSettings settings = read_fit_settings(request);
        settings.estimate_optional_threshold = false;
        const std::string key = request.option_str("distribution", "None");
        const double conf = normalize_conf_level(request.option_double("confidence_level", request.preferences.confidence_level));
        const bool boot = request.option_bool("bootstrap", false);
        const int samples = std::clamp(request.option_int("bootstrap_samples", 1000), 100, 20000);
        const bool efron = request.option_bool("efron_correction", true);
        const double floor = settings.threshold.value_or(0.0);

        std::optional<DistributionFit> fit;
        if (to_lower_ascii(key) != "none") {
            auto r = fit_censored_distribution(key, obs, settings, job);
            if (!r) return r.error();
            fit = std::move(*r);
        }
        const KmtEstimate kmt = kmt_estimate(obs, efron, floor, job);

        // The estimate is known up to each location; between the locations its shape is an assumption.
        std::vector<double> at;
        for (const auto& p : kmt.pieces) {
            if (at.empty() || at.back() < p.a) at.push_back(p.a);
        }
        if (at.empty()) return true;
        for (auto p = kmt.pieces.rbegin(); p != kmt.pieces.rend(); ++p) {  // the end of the last interval, where the estimate is 1
            if (p->beyond) continue;
            if (p->b > at.back() && std::isfinite(p->b)) at.push_back(p->b);
            break;
        }

        std::vector<double> prop;
        if (fit) prop = properties(*fit);
        std::vector<std::vector<double>> boot_param(fit ? fit->params.size() : 0), boot_prop(prop.size()), boot_surv(at.size());
        int failed = 0;
        if (boot) {
            std::mt19937_64 rng(static_cast<std::uint64_t>(std::max(1, request.option_int("seed", 12345))));
            std::vector<CensoredObs> re(obs.size());
            for (int b = 0; b < samples; ++b) {
                job.throw_if_cancelled();
                if (b % 16 == 0) job.report_progress(static_cast<double>(b) / samples, "Bootstrap");
                for (auto& o : re) {
                    o = obs[std::min(obs.size() - 1, static_cast<std::size_t>(uniform01(rng) * static_cast<double>(obs.size())))];
                }
                const auto e = kmt_estimate(re, efron, floor, job);
                for (std::size_t i = 0; i < at.size(); ++i) boot_surv[i].push_back(1.0 - e.known_cdf(at[i]));
                if (!fit) continue;
                const auto r = fit_censored_distribution(key, re, settings, job);
                if (!r) {
                    ++failed;
                    continue;
                }
                const auto q = properties(*r);
                for (std::size_t i = 0; i < boot_param.size(); ++i) boot_param[i].push_back(r->params[i]);
                for (std::size_t i = 0; i < boot_prop.size(); ++i) boot_prop[i].push_back(q[i]);
            }
        }
        const std::string pct = fmt_num(100.0 * conf, 4) + "% ";
        const std::string note = "Bootstrap percentile limits from " + std::to_string(samples) + " subsamples.";

        std::vector<double> lcl(at.size(), kNaN), ucl(at.size(), kNaN), cdf(at.size()), surv(at.size());
        TableOutput t;
        t.key = "nonparametric";
        t.title = "Kaplan-Meier-Turnbull Estimates";
        t.headers = {sample.name, "CDF", "Survival"};
        if (boot) append(t.headers, std::vector<std::string>{pct + "LCL", pct + "UCL"});
        for (std::size_t i = 0; i < at.size(); ++i) {
            cdf[i] = kmt.known_cdf(at[i]);
            surv[i] = 1.0 - cdf[i];
            t.rows.push_back({at[i], cdf[i], surv[i]});
            if (!boot) continue;
            std::tie(lcl[i], ucl[i]) = percentile_limits(boot_surv[i], conf);
            append(t.rows.back(), std::vector<CellValue>{num_cell(lcl[i]), num_cell(ucl[i])});
        }
        if (boot) t.footnotes.push_back("Limits of the survival function. " + note);
        if (request.output_enabled("nonparametric")) out.tables.push_back(std::move(t));
        using st::model::Column;
        out.saveable_columns.push_back({"kmt_x", Column::make_numeric("KMTX", at)});
        out.saveable_columns.push_back({"kmt_cdf", Column::make_numeric("KMTCDF", cdf)});
        out.saveable_columns.push_back({"kmt_survival", Column::make_numeric("KMTSURV", surv)});

        const double mean = kmt.mean(), sd = kmt.sd();
        out.scalars["kmt_mean"] = mean;
        out.scalars["kmt_sd"] = sd;
        out.scalars["kmt_se"] = sd / std::sqrt(static_cast<double>(obs.size()));
        if (request.output_enabled("kmt_statistics")) {
            TableOutput m;
            m.key = "kmt_statistics";
            m.title = "Statistics of the Nonparametric Estimate";
            m.headers = {"Statistic", "Value"};
            m.rows = {{"Mean", mean}, {"Standard deviation", sd}, {"Standard error", out.scalars["kmt_se"]}};
            m.footnotes.push_back("Probability beyond the largest right-censored value is placed at that value; within an interval it is spread evenly.");
            out.tables.push_back(std::move(m));
        }

        std::vector<NamedDist> dists;
        if (fit) {
            dists.push_back({fit->label, fit->f, false});
            out.scalars["fit_log_likelihood"] = fit->log_likelihood;
            for (std::size_t i = 0; i < fit->params.size(); ++i) out.scalars["fit_" + scalar_key(fit->param_names[i])] = fit->params[i];
            static const char* const names[] = {"Mean", "Standard deviation", "Median", "Lower quartile", "Upper quartile", "Interquartile range"};
            static const char* const keys[] = {"fit_property_mean", "fit_property_sd", "fit_median", "fit_lower_quartile", "fit_upper_quartile", "fit_iqr"};
            TableOutput f;
            f.key = "fitted_distribution";
            f.title = "Fitted Distribution: " + fit->label;
            f.headers = {"Quantity", "Estimate"};
            if (boot) append(f.headers, std::vector<std::string>{pct + "LCL", pct + "UCL"});
            const auto add = [&](const std::string& label, double v, const std::vector<double>& b) {
                f.rows.push_back({label, num_cell(v)});
                if (!boot) return;
                const auto [lo, hi] = percentile_limits(b, conf);
                append(f.rows.back(), std::vector<CellValue>{num_cell(lo), num_cell(hi)});
            };
            for (std::size_t i = 0; i < fit->params.size(); ++i) add("Parameter: " + fit->param_names[i], fit->params[i], boot_param[i]);
            for (std::size_t i = 0; i < prop.size(); ++i) {
                add(names[i], prop[i], boot_prop[i]);
                if (std::isfinite(prop[i])) out.scalars[keys[i]] = prop[i];
            }
            if (fit->threshold != 0.0) f.footnotes.push_back("Lower threshold (specified): " + fmt_num(fit->threshold));
            f.footnotes.push_back("Log-likelihood = " + fmt_num(fit->log_likelihood));
            if (!std::isfinite(prop[0]) || !std::isfinite(prop[1])) f.footnotes.push_back("Blank: the mean or standard deviation is not finite.");
            if (boot) f.footnotes.push_back(note);
            if (failed > 0) {
                f.footnotes.push_back(std::to_string(failed) + " subsamples could not be fitted and were left out of the limits.");
                out.warnings.push_back("The distribution could not be fitted to " + std::to_string(failed) + " of " + std::to_string(samples) +
                                       " bootstrap subsamples.");
            }
            if (request.output_enabled("fitted_distribution")) out.tables.push_back(std::move(f));
            add_distribution_panes(out, request, *panes, dists, sample.name);
        }
        // The nonparametric critical values stand next to the parametric ones.
        std::vector<double> crit;
        for (double p : panes->critical_p) crit.push_back(kmt.quantile(p));
        if (request.output_enabled("critical_values")) {
            const auto it = std::find_if(out.tables.begin(), out.tables.end(), [](const TableOutput& c) { return c.key == "critical_values"; });
            if (it != out.tables.end()) {
                it->headers.push_back("Kaplan-Meier-Turnbull");
                for (std::size_t i = 0; i < crit.size(); ++i) it->rows[i].push_back(num_cell(crit[i]));
            } else {
                TableOutput c;
                c.key = "critical_values";
                c.title = "Critical Values for " + sample.name;
                c.headers = {"Lower Tail Area (<=)", "Kaplan-Meier-Turnbull"};
                for (std::size_t i = 0; i < crit.size(); ++i) c.rows.push_back({panes->critical_p[i], num_cell(crit[i])});
                out.tables.push_back(std::move(c));
            }
        }
        out.saveable_columns.push_back({"kmt_critical", Column::make_numeric("KMTCRIT", crit)});

        const double pad = 0.1 * (x_max - x_min);
        if (request.output_enabled("observations_plot", false)) {
            PlotSpec p;
            p.key = "observations_plot";
            p.title = "Scatterplot of the Observations - " + sample.name;
            p.kind = PlotKind::ErrorBar;
            p.x_label = "Observation";
            p.y_label = sample.name;
            PlotSeries s;
            s.name = "Range of possible values";
            s.kind = PlotKind::ErrorBar;
            s.color = palette_color(0);
            for (std::size_t i = 0; i < obs.size(); ++i) {
                const double lo = std::isfinite(obs[i].lo) ? obs[i].lo : std::min(floor, x_min);
                const double hi = std::isfinite(obs[i].hi) ? obs[i].hi : x_max + pad;
                s.x.push_back(static_cast<double>(i + 1));
                s.y.push_back(0.5 * (lo + hi));
                s.lower.push_back(lo);
                s.upper.push_back(hi);
            }
            s.show_line = false;
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }
        if (fit && request.output_enabled("distribution_plot", false)) {
            const auto a = optional_double(request, "shade_lower"), b = optional_double(request, "shade_upper");
            PlotSpec p;
            p.key = "distribution_plot";
            p.title = "Fitted Distribution: " + fit->label;
            p.kind = PlotKind::Line;
            p.x_label = sample.name;
            p.y_label = "Density";
            std::vector<double> xs, ys;
            const double from = std::max(x_min - pad, fit->f.quantile(1e-6)), to = std::max(x_max + pad, from + 1e-9 * std::abs(from));
            for (int i = 0; i <= 200; ++i) {
                xs.push_back(from + (to - from) * i / 200.0);
                const double y = fit->f.pdf(xs.back());
                ys.push_back(std::isfinite(y) ? y : kNaN);
            }
            if (a || b) {
                PlotSeries s = curve("Shaded area", {}, {}, palette_color(1));
                for (std::size_t i = 0; i < xs.size(); ++i) {
                    if ((a && xs[i] < *a) || (b && xs[i] > *b) || std::isnan(ys[i])) continue;
                    s.x.push_back(xs[i]);
                    s.y.push_back(ys[i]);
                    s.lower.push_back(0.0);
                    s.upper.push_back(ys[i]);
                }
                const double area = a && b && *b < *a ? 0.0 : (b ? fit->f.cdf(*b) : 1.0) - (a ? fit->f.cdf(*a) : 0.0);
                p.subtitle = "Shaded area = " + fmt_num(area);
                out.scalars["shaded_area"] = area;
                p.series.push_back(std::move(s));
            }
            p.series.push_back(curve(fit->label, std::move(xs), std::move(ys), palette_color(0)));
            out.plots.push_back(std::move(p));
        }
        if (request.output_enabled("box_plot", false)) {
            PlotSpec p;
            p.key = "box_plot";
            p.title = "Box-and-Whisker Plot (nonparametric percentiles) - " + sample.name;
            p.subtitle = "Whiskers: 1st and 99th percentiles";
            p.kind = PlotKind::BoxWhisker;
            p.x_label = sample.name;
            PlotSeries s;
            s.name = sample.name;
            s.kind = PlotKind::BoxWhisker;
            s.color = palette_color(0);
            s.x = {1.0};
            s.labels = {sample.name};
            s.y = {mean};
            s.size = {kmt.quantile(0.01)};
            s.lower = {kmt.quantile(0.25)};
            s.extra = {kmt.quantile(0.5)};
            s.upper = {kmt.quantile(0.75)};
            s.z = {kmt.quantile(0.99)};
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }
        if (fit && request.output_enabled("qq_plot", false)) {
            std::vector<double> v;
            for (const auto& o : obs) {
                if (!o.right() && !o.left()) v.push_back(0.5 * (o.lo + o.hi));
            }
            std::sort(v.begin(), v.end());
            std::vector<double> q;
            for (double x : v) q.push_back(0.5 * (kmt.known_cdf(x) + kmt.known_cdf(x, true)));
            out.plots.push_back(quantile_quantile_plot(v, q, dists.front(), sample.name));
        }
        const auto curves = [&](const char* k, const std::string& title, bool survival) {
            PlotSpec p;
            p.key = k;
            p.title = title + " - " + sample.name;
            p.kind = PlotKind::Line;
            p.x_label = sample.name;
            p.y_label = survival ? "Survival probability" : "Cumulative probability";
            const auto v = [&](double c) { return survival ? 1.0 - c : c; };
            std::vector<double> xs = {x_min - 0.5 * pad}, ys = {v(0.0)};
            double c = 0.0;
            for (const auto& q : kmt.pieces) {
                if (q.beyond) continue;
                append(xs, std::vector<double>{q.a, q.b});
                append(ys, std::vector<double>{v(c), v(std::min(1.0, c + q.mass))});
                c += q.mass;
            }
            p.series.push_back(curve("Kaplan-Meier-Turnbull", std::move(xs), std::move(ys), palette_color(0)));
            if (fit) {
                std::vector<double> gx, gy;
                for (int i = 0; i <= 200; ++i) {
                    gx.push_back(x_min - 0.5 * pad + (x_max - x_min + pad) * i / 200.0);
                    gy.push_back(survival ? fit->f.sf(gx.back()) : fit->f.cdf(gx.back()));
                }
                p.series.push_back(curve(fit->label, std::move(gx), std::move(gy), palette_color(1)));
            }
            if (boot) {
                std::vector<double> lo, hi;
                for (std::size_t i = 0; i < at.size(); ++i) {
                    lo.push_back(survival ? lcl[i] : 1.0 - ucl[i]);
                    hi.push_back(survival ? ucl[i] : 1.0 - lcl[i]);
                }
                p.series.push_back(curve(pct + "lower limit", at, std::move(lo), palette_color(2), "dash"));
                p.series.push_back(curve(pct + "upper limit", at, std::move(hi), palette_color(2), "dash"));
            }
            out.plots.push_back(std::move(p));
        };
        if (request.output_enabled("cdf_plot", false)) curves("cdf_plot", "Cumulative Distribution", false);
        if (request.output_enabled("survival_plot", false)) curves("survival_plot", "Survival Function", true);
        return true;
    }
};

}  // namespace

void register_censored_describe_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<CensoredProcedure>());
    registry.register_procedure(std::make_shared<CensoredOneVarProcedure>());
}

}  // namespace st::proc
