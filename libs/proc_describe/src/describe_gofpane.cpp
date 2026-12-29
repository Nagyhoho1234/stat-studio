#include "describe_gofpane.hpp"

#include "describe_edftables.hpp"
#include "describe_fitpanes.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace st::proc::detail {

using namespace st::engine;

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
}  // namespace

// Common value of all censored observations on one side; NaN when they differ, infinite when there are none.
double censoring_value(const std::vector<CensoredObs>& obs, bool right) {
    double v = right ? kInf : -kInf;
    bool first = true;
    for (const auto& o : obs) {
        if (right ? !o.right() : !o.left()) continue;
        const double e = right ? o.lo : o.hi;
        if (!first && e != v) return kNaN;
        v = e;
        first = false;
    }
    return v;
}

GofValues gof_values(const std::vector<CensoredObs>& obs, const DistFunctions& f, CensorType type) {
    GofValues g;
    std::vector<double> z;
    std::size_t left = 0, right = 0;
    for (const auto& o : obs) {
        if (o.exact()) z.push_back(f.cdf(o.lo));
        else if (o.right()) ++right;
        else ++left;
    }
    const double n = static_cast<double>(obs.size());
    if (type == CensorType::Random && left + right > 0) {
        g.s = edf_random_censoring(obs, f.cdf);
        g.n = n;
        return g;
    }
    if (left + right > 0) {
        const double a = left == 0 ? 0.0 : type == CensorType::TypeI ? f.cdf(censoring_value(obs, false)) : static_cast<double>(left) / n;
        const double b = right == 0 ? 1.0 : type == CensorType::TypeI ? f.cdf(censoring_value(obs, true)) : 1.0 - static_cast<double>(right) / n;
        if (!(b > a)) {  // the fitted distribution has nothing between the censoring values
            g.s = {kNaN, kNaN, kNaN, kNaN, kNaN, kNaN, kNaN};
            g.n = static_cast<double>(z.size());
            return g;
        }
        for (double& v : z) v = std::clamp((v - a) / (b - a), 0.0, 1.0);
    }
    std::sort(z.begin(), z.end());
    g.s = edf_statistics(z);
    g.n = static_cast<double>(z.size());
    return g;
}

namespace {
const std::vector<std::pair<const char*, double EdfStatistics::*>>& gof_tests() {
    static const std::vector<std::pair<const char*, double EdfStatistics::*>> t = {
        {"Kolmogorov-Smirnov D+", &EdfStatistics::d_plus}, {"Kolmogorov-Smirnov D-", &EdfStatistics::d_minus},
        {"Kolmogorov-Smirnov D", &EdfStatistics::d},       {"Kuiper V", &EdfStatistics::v},
        {"Cramer-von Mises W^2", &EdfStatistics::w2},      {"Watson U^2", &EdfStatistics::u2},
        {"Anderson-Darling A^2", &EdfStatistics::a2}};
    return t;
}

// Censoring times for simulated random censoring: the Kaplan-Meier estimate of the censoring distribution.
struct CensoringTimes {
    std::vector<double> value, cumulative;
    [[nodiscard]] double draw(double u) const {
        const auto it = std::lower_bound(cumulative.begin(), cumulative.end(), u);
        return it == cumulative.end() ? kInf : value[static_cast<std::size_t>(it - cumulative.begin())];
    }
};

CensoringTimes censoring_times(const std::vector<CensoredObs>& obs, bool right) {
    std::vector<std::pair<double, int>> v;  // events come before the censored values they are tied with
    for (const auto& o : obs) {
        const double x = o.exact() ? o.lo : right ? o.lo : o.hi;
        v.emplace_back(right ? x : -x, o.exact() ? 0 : 1);
    }
    std::sort(v.begin(), v.end());
    CensoringTimes t;
    double surv = 1.0;
    const double n = static_cast<double>(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (v[i].second == 0) continue;
        surv *= 1.0 - 1.0 / (n - static_cast<double>(i));
        t.value.push_back(v[i].first);
        t.cumulative.push_back(1.0 - surv);
    }
    return t;
}

// The tables for the normal distribution assume the usual standard deviation with divisor n - 1.
GofValues table_values(const std::vector<CensoredObs>& obs, const DistributionFit& fit, const GofValues& g) {
    const std::string key = fit.info->key;
    if (key != "Normal" && key != "Lognormal") return g;
    std::vector<double> x;
    for (const auto& o : obs) x.push_back(key == "Lognormal" ? std::log(o.lo - fit.threshold) : o.lo);
    const auto s = st::math::compute_summary_stats(x);
    if (!(s.stddev > 0.0)) return g;
    for (double& v : x) v = st::math::normal_cdf(v, s.mean, s.stddev);
    std::sort(x.begin(), x.end());
    return {edf_statistics(x), g.n};
}

// Parametric bootstrap P-values: samples from the fitted distribution are censored like the data and refitted,
// so the estimation of the parameters is taken into account. Empty when the mechanism cannot be simulated.
std::vector<double> simulated_pvalues(const std::string& key, const DistributionFit& fit, const std::vector<CensoredObs>& obs,
                                      const CensFitSettings& settings, CensorType type, const GofValues& observed, int samples,
                                      std::uint64_t seed, int& used, const st::core::JobContext& job) {
    const std::size_t n = obs.size();
    const auto left = static_cast<std::size_t>(std::count_if(obs.begin(), obs.end(), [](const auto& o) { return o.left(); }));
    const auto right = static_cast<std::size_t>(std::count_if(obs.begin(), obs.end(), [](const auto& o) { return o.right(); }));
    if (type == CensorType::Random && left > 0 && right > 0) return {};
    const auto& tests = gof_tests();
    std::vector<int> exceed(tests.size(), 0);
    CensoringTimes times;
    if (type == CensorType::Random && left + right > 0) times = censoring_times(obs, right > 0);
    const double lo = censoring_value(obs, false), hi = censoring_value(obs, true);
    // DISTFIT and TOLERANCE use the standard deviation with divisor n - 1; the refitted samples then need the same one.
    const bool usual_sd = left + right == 0 && observed.s.d == table_values(obs, fit, observed).s.d;
    std::mt19937_64 rng(seed);
    used = 0;
    for (int b = 0; b < samples; ++b) {
        job.throw_if_cancelled();
        if (b % 16 == 0) job.report_progress(static_cast<double>(b) / samples, "Simulating P-values");
        std::vector<double> x(n);
        for (double& v : x) v = fit.f.quantile(uniform01(rng));
        std::vector<CensoredObs> sim;
        sim.reserve(n);
        if (type == CensorType::TypeII) {
            std::sort(x.begin(), x.end());
            for (std::size_t i = 0; i < n; ++i) {
                if (i < left) sim.push_back({-kInf, x[left]});
                else if (i >= n - right) sim.push_back({x[n - right - 1], kInf});
                else sim.push_back({x[i], x[i]});
            }
        } else {
            for (double v : x) {
                if (type == CensorType::TypeI) {
                    sim.push_back(v > hi ? CensoredObs{hi, kInf} : v < lo ? CensoredObs{-kInf, lo} : CensoredObs{v, v});
                } else if (left + right == 0) {
                    sim.push_back({v, v});
                } else {
                    const double c = times.draw(uniform01(rng));
                    if (right > 0) sim.push_back(v > c ? CensoredObs{c, kInf} : CensoredObs{v, v});
                    else sim.push_back(-v > c ? CensoredObs{-kInf, -c} : CensoredObs{v, v});
                }
            }
        }
        const auto refit = fit_censored_distribution(key, sim, settings, job);
        if (!refit) continue;
        auto g = gof_values(sim, refit->f, type);
        if (std::isnan(g.s.d)) continue;
        if (usual_sd) g = table_values(sim, *refit, g);
        ++used;
        for (std::size_t i = 0; i < tests.size(); ++i) {
            if (g.s.*tests[i].second >= observed.s.*tests[i].second) ++exceed[i];
        }
    }
    std::vector<double> p(tests.size(), kNaN);
    for (std::size_t i = 0; i < tests.size() && used >= 50; ++i) {
        if (std::isfinite(observed.s.*tests[i].second)) p[i] = (1.0 + exceed[i]) / (1.0 + used);
    }
    return p;
}
}  // namespace

// Equiprobable classes, merged where censoring hides the class of an observation.
Chi2Gof censored_chi2(const std::vector<CensoredObs>& obs, const DistributionFit& fit, double classes) {
    double left_max = -kInf, right_min = kInf;
    std::vector<double> exact;
    for (const auto& o : obs) {
        if (o.exact()) exact.push_back(o.lo);
        else if (o.left()) left_max = std::max(left_max, o.hi);
        else right_min = std::min(right_min, o.lo);
    }
    std::sort(exact.begin(), exact.end());
    const double n = static_cast<double>(obs.size());
    const int q = static_cast<int>(std::clamp(classes, 1.0, 1000.0));
    std::vector<double> cut;  // inner limits that remain after merging
    for (int i = 1; i < q; ++i) {
        const double c = fit.f.quantile(static_cast<double>(i) / q);
        if (c >= left_max && c <= right_min && (cut.empty() || c > cut.back())) cut.push_back(c);
    }
    Chi2Gof g;
    double lower = -kInf;
    for (std::size_t i = 0; i <= cut.size(); ++i) {
        const double upper = i < cut.size() ? cut[i] : kInf;
        const double p = (i < cut.size() ? fit.f.cdf(upper) : 1.0) - (i > 0 ? fit.f.cdf(lower) : 0.0);
        double count = static_cast<double>(std::upper_bound(exact.begin(), exact.end(), upper) -
                                           std::upper_bound(exact.begin(), exact.end(), lower));
        for (const auto& o : obs) {
            if ((o.left() && i == 0) || (o.right() && i == cut.size())) count += 1.0;
        }
        g.classes.push_back({lower, upper, count, n * p});
        lower = upper;
    }
    finish_chi2(g, fit.estimated);
    return g;
}

st::core::Result<bool> add_goodness_of_fit(ProcedureOutput& out, const ProcedureRequest& request, const std::vector<CensoredObs>& obs,
                                           const std::string& name,
                                                  const std::vector<DistributionFit>& fits, const std::vector<std::string>& keys,
                                                  const CensFitSettings& settings, CensorType type, const st::core::JobContext& job,
                                                  const CensFitSettings* first_settings) {
    if (type != CensorType::Random &&
        (std::isnan(censoring_value(obs, true)) || std::isnan(censoring_value(obs, false)))) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Type I and Type II censoring require all left-censored values, and all right-censored values, to be equal");
    }
    if (type == CensorType::TypeI) {
        const double lo = censoring_value(obs, false), hi = censoring_value(obs, true);
        if (std::any_of(obs.begin(), obs.end(), [&](const auto& o) { return o.exact() && (o.lo < lo || o.lo > hi); })) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Type I censoring requires all uncensored values to lie between the censoring values");
        }
    }
    if (!request.output_enabled("goodness_of_fit")) return true;
    TableOutput t;
    t.key = "goodness_of_fit";
    t.title = "Goodness-of-Fit Tests for " + name;
    t.headers = {"Distribution", "Test", "Statistic", "Modified Form", "P-Value (general)", "P-Value (simulated)"};
    const bool specific = request.option_bool("specific_pvalues", true);
    if (specific) append(t.headers, std::vector<std::string>{"Modified Form (specific)", "P-Value (specific)"});
    const bool complete = std::all_of(obs.begin(), obs.end(), [](const auto& o) { return o.exact(); });
    bool tabulated = false, missing = false;
    const int samples = std::clamp(request.option_int("gof_simulations", 0), 0, 10000);
    const auto seed = static_cast<std::uint64_t>(std::max(1, request.option_int("seed", 12345)));
    bool any = false, discrete = false;
    for (std::size_t j = 0; j < fits.size(); ++j) {
        if (fits[j].info->discrete) {
            discrete = true;
            continue;
        }
        const auto g = gof_values(obs, fits[j].f, type);
        if (std::isnan(g.s.d)) continue;
        any = true;
        std::vector<double> sim;
        int used = 0;
        if (samples > 0) {
            sim = simulated_pvalues(keys[j], fits[j], obs, j == 0 && first_settings ? *first_settings : settings, type, g, samples, seed, used, job);
            if (used < samples) {
                t.footnotes.push_back(fits[j].label + ": " + std::to_string(samples - used) + " of " + std::to_string(samples) +
                                      " simulated samples could not be fitted and were left out" + (used < 50 ? "; too few remain." : "."));
            }
        }
        const auto& tests = gof_tests();
        const auto table = specific && complete ? table_values(obs, fits[j], g) : g;
        for (std::size_t i = 0; i < tests.size(); ++i) {
            const double v = g.s.*tests[i].second;
            if (std::isnan(v)) continue;
            const bool ks = i == 2;
            const double root = std::sqrt(g.n);
            const double p = ks ? ks_general_pvalue(root * v) : kNaN;
            const auto test = static_cast<EdfTest>(i);
            // With random censoring the statistics use the Kaplan-Meier estimate, to which only the formula for D is applied.
            EdfPValue general{ks ? v * (root + 0.12 + 0.11 / root) : kNaN, {}};
            if (complete || type != CensorType::Random) general = general_edf_pvalue(test, v, g.n);
            if (!std::isfinite(v)) general = {kNaN, {}};  // a value at the end of the fitted range
            t.rows.push_back({fits[j].label, tests[i].first, num_cell(std::isfinite(v) ? v : kNaN),
                              num_cell(std::isfinite(general.modified) ? general.modified : kNaN), ks ? num_cell(p) : general.p,
                              num_cell(sim.empty() ? kNaN : sim[i])});
            if (specific) {
                const auto s = complete && std::isfinite(table.s.*tests[i].second) ? specific_edf_pvalue(fits[j].info->key, fits[j].params, fits[j].estimated, test, table.s.*tests[i].second, g.n) : std::nullopt;
                t.rows.back().push_back(num_cell(s && std::isfinite(s->modified) ? s->modified : kNaN));
                t.rows.back().push_back(s ? s->p : CellValue{});
                (s ? tabulated : missing) = true;
            }
            if (j == 0 && ks) {
                out.scalars["ks_d"] = v;
                out.scalars["ks_pvalue"] = p;
                if (!sim.empty() && std::isfinite(sim[i])) out.scalars["ks_pvalue_simulated"] = sim[i];
            }
            if (j == 0 && i == 3) out.scalars["kuiper_v"] = v;
            if (j == 0 && i == 6 && std::isfinite(v)) out.scalars["anderson_darling"] = v;
        }
    }
    if (discrete) t.footnotes.push_back("These tests are defined for continuous distributions; use the chi-squared test for discrete ones.");
    else if (!any && type != CensorType::Random) t.footnotes.push_back("Not computable: the fitted distribution has no probability between the censoring values.");
    else if (!any) t.footnotes.push_back("Not computable: with random censoring the values may be censored on one side only.");
    if (any) {
        t.footnotes.push_back("The general P-value applies to all distributions. It ignores that the parameters were estimated, so it is conservative "
                              "(too large).");
        if (tabulated) {
            t.footnotes.push_back("The specific P-value compares the specific modified form with critical values made for this distribution with "
                                  "estimated parameters.");
        }
        if (missing) {
            t.footnotes.push_back(std::string("No specific table is available where the last column is blank") +
                                  (complete ? "" : " (the tables are for uncensored samples)") + "; use the simulated P-value there.");
        }
        t.footnotes.push_back(samples > 0 ? "Simulated P-values allow for estimated parameters (" + std::to_string(samples) + " samples)."
                                          : std::string("For a P-value that allows for estimated parameters with any distribution, set the option 'Simulated samples for P-values' "
                                                        "(gof_simulations), for example to 1000."));
    }
    out.tables.push_back(std::move(t));
    return true;
}

}  // namespace st::proc::detail
