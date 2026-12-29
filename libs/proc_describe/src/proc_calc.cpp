// =============================================================================
//  proc_calc.cpp — PROBDIST, SAMPDIST, SIXSIGMA
// =============================================================================

#include "describe_fitpanes.hpp"
#include "describe_helpers.hpp"
#include "describe_probdist.hpp"

#include "st/engine/registry.hpp"
#include "st/math/distributions.hpp"
#include "st/math/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace st::proc {

using namespace st::engine;
using namespace st::proc::detail;

namespace {

std::vector<std::string> dist_choices() {
    std::vector<std::string> out;
    for (const auto& d : all_dist_info()) out.emplace_back(d.key);
    return out;
}

std::string param_help(std::size_t index) {
    std::string out;
    for (const auto& d : all_dist_info()) {
        if (d.params[index].rule == ParamRule::None) continue;
        out += (out.empty() ? "" : "; ") + std::string(d.key) + ": " + d.params[index].name + " " +
               fmt_num(d.params[index].default_value);
    }
    return out;
}

constexpr std::size_t kMaxParamSets = 5;

// "10,2; 10,3": further sets of parameters. A blank or missing parameter takes the distribution's default.
st::core::Result<std::vector<std::vector<double>>> parse_parameter_sets(const std::string& text, const DistInfo& info) {
    using Sets = std::vector<std::vector<double>>;
    const auto fail = [](const std::string& m) { return st::core::make_error(st::core::ErrorCode::InvalidArgument, "parameter_sets: " + m); };
    Sets sets;
    if (text.find_first_not_of(" \t") == std::string::npos) return sets;
    std::size_t start = 0;
    while (start <= text.size()) {
        const std::size_t end = std::min(text.find(';', start), text.size());
        const std::string part = text.substr(start, end - start);
        start = end + 1;
        if (part.find_first_not_of(" \t") == std::string::npos) continue;
        if (sets.size() + 1 >= kMaxParamSets) return fail("at most 4 further sets");
        const auto values = parse_number_list(part, "parameter_sets", kMaxDistParams);
        if (!values) return values.error();
        std::array<std::optional<double>, kMaxDistParams> given{};
        for (std::size_t i = 0; i < values->size(); ++i) {
            if (info.params[i].rule == ParamRule::None) return fail(std::string(info.label) + " has fewer parameters: " + part);
            given[i] = (*values)[i];
        }
        auto resolved = resolve_params(info, given);
        if (!resolved) return resolved.error();
        sets.push_back(std::move(*resolved));
    }
    return sets;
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
            "Computes PDF/PMF, CDF, upper tail probability, and inverse CDF (quantiles) for 50 continuous and discrete distributions with curve plot.",
            "Probability Distributions.md",
            {"pdf", "cdf", "quantile", "normal", "t", "chi2", "f", "binomial", "poisson"},
            {"PROBCALC", "DISTRIBUTIONS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"distribution", "Distribution", OptionKind::Enum, "Normal", 0.0, 0.0, false,
             dist_choices(), "Probability distribution family"},
            {"param1", "Parameter 1", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "First parameter (" + param_help(0) + "); blank = the distribution's default"},
            {"param2", "Parameter 2", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Second parameter (" + param_help(1) + "); blank = the distribution's default"},
            {"param3", "Parameter 3", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Third parameter (" + param_help(2) + "); blank = the distribution's default"},
            {"param4", "Parameter 4", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Fourth parameter (" + param_help(3) + "); blank = the distribution's default"},
            {"x", "Value x", OptionKind::Double, 1.96, 0.0, 0.0, false, {}, "Point at which to evaluate PDF/CDF"},
            {"p", "Cumulative probability p", OptionKind::Double, 0.975, 1e-6, 1.0 - 1e-6, true, {}, "Probability for inverse CDF quantile"},
            {"parameter_sets", "Further parameter sets", OptionKind::String, "", 0.0, 0.0, false, {},
             "Up to 4 more distributions of the same family, e.g. 10,2; 10,3"},
            {"x_values", "Random variable", OptionKind::String, "", 0.0, 0.0, false, {}, "Up to 5 comma-separated X values; blank = the value x"},
            {"p_values", "CDF", OptionKind::String, "", 0.0, 0.0, false, {}, "Up to 5 comma-separated probabilities; blank = the probability p"},
            {"random_size", "Random numbers", OptionKind::Int, 100, 1.0, 1000000.0, true, {}, "How many random numbers are generated from each distribution"},
            {"seed", "Random seed", OptionKind::Int, 12345, 1.0, 2147483647.0, true, {}, "The same seed gives the same random numbers"},
            {"shading", "Shading (density)", OptionKind::Enum, "None", 0.0, 0.0, false, {"None", "Below", "Above", "Between", "Beyond"},
             "Single continuous distribution: shade below the lower limit, above the upper limit, between or beyond the limits"},
            {"shade_lower", "Lower limit (shading)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, ""},
            {"shade_upper", "Upper limit (shading)", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"values", "Distribution Values", OutputKind::Table, true, {}},
            {"quantiles", "Critical Values Table", OutputKind::Table, true, {}},
            {"cumulative", "Cumulative Distribution", OutputKind::Table, true, {}},
            {"inverse_cdf", "Inverse CDF", OutputKind::Table, true, {}},
            {"random_numbers", "Random Numbers", OutputKind::Table, false, {}},
            {"pdf_plot", "Density / Mass Curve", OutputKind::Plot, true, {}},
            {"cdf_plot", "Cumulative Distribution Curve", OutputKind::Plot, true, {}},
            {"survivor_plot", "Survivor Function", OutputKind::Plot, false, {}},
            {"log_survivor_plot", "Log Survivor Function", OutputKind::Plot, false, {}},
            {"hazard_plot", "Hazard Function", OutputKind::Plot, false, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override {
        std::vector<SaveItemSpec> s;
        for (std::size_t i = 1; i <= kMaxParamSets; ++i) {
            const std::string n = std::to_string(i);
            s.push_back({random_key(i - 1), "Random numbers for Dist. " + n, "RAND" + n, "Random numbers from distribution " + n});
        }
        return s;
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& /*databook*/,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const std::string dist_name = request.option_str("distribution", "Normal");
        const DistInfo* found = find_dist_info(dist_name);
        if (!found) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Unknown distribution: " + dist_name);
        const DistInfo& info = *found;
        const bool discrete = info.discrete;
        const auto params_res = resolve_params(info, {optional_double(request, "param1"), optional_double(request, "param2"),
                                                      optional_double(request, "param3"), optional_double(request, "param4")});
        if (!params_res) return params_res.error();
        const auto& params = *params_res;
        const DistFunctions dist = make_dist_functions(info, params);
        const std::string dist_label = info.label;
        const double x_eval = request.option_double("x", 1.96);
        const double prob = request.option_double("p", 0.975);
        if (!std::isfinite(x_eval)) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "x must be a finite number");
        if (!(prob > 0.0 && prob < 1.0)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "p must be between 0 and 1");
        }

        const double pdf_v = dist.pdf(x_eval);
        const double cdf_v = dist.cdf(x_eval);
        const double sf_v = dist.sf(x_eval);
        const double inv_v = dist.quantile(prob);
        if (std::isnan(pdf_v) || std::isnan(cdf_v) || std::isnan(sf_v)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "The distribution cannot be evaluated for these parameters");
        }

        struct Member { std::string label; std::vector<double> params; DistFunctions f; };
        std::vector<Member> members = {{describe_params(info, params), params, dist}};
        const auto further = parse_parameter_sets(request.option_str("parameter_sets", ""), info);
        if (!further) return further.error();
        for (const auto& ps : *further) members.push_back({describe_params(info, ps), ps, make_dist_functions(info, ps)});
        auto xs_res = parse_number_list(request.option_str("x_values", ""), "x_values", 5);
        if (!xs_res) return xs_res.error();
        auto ps_res = parse_number_list(request.option_str("p_values", ""), "p_values", 5);
        if (!ps_res) return ps_res.error();
        for (double q : *ps_res) {
            if (!(q > 0.0 && q < 1.0)) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "p_values must be between 0 and 1");
        }
        const bool many = members.size() > 1;
        const bool many_x = many || !xs_res->empty(), many_p = many || !ps_res->empty();
        if (xs_res->empty()) xs_res->push_back(x_eval);
        if (ps_res->empty()) ps_res->push_back(prob);

        ProcedureOutput out;
        out.procedure_id = "PROBDIST";
        out.title = "Probability Distribution - " + dist_label;
        out.scalars["pdf"] = pdf_v;
        out.scalars["cdf"] = cdf_v;
        out.scalars["upper_tail"] = sf_v;
        if (!std::isnan(inv_v)) out.scalars["quantile"] = inv_v;

        if (request.output_enabled("values")) {
            TableOutput t;
            t.key = "values";
            t.title = dist_label + " Evaluation";
            t.headers = {"Quantity", "Value"};
            t.rows = {
                {"Distribution", dist_label},
                {"x", x_eval},
                {discrete ? "PMF P(X = x)" : "PDF f(x)", pdf_v},
                {"CDF P(X <= x)", cdf_v},
                {"Upper tail P(X > x)", num_cell(sf_v)},
                {"Probability p", prob},
                {"Inverse CDF F^-1(p)", num_cell(inv_v)}
            };
            for (std::size_t i = 0; i < params.size(); ++i) {
                t.rows.insert(t.rows.begin() + 1 + static_cast<std::ptrdiff_t>(i), {info.params[i].name, params[i]});
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("quantiles")) {
            TableOutput t;
            t.key = "quantiles";
            t.title = "Selected Quantiles";
            t.headers = {"Cumulative Prob.", "Quantile"};
            for (double q : {0.005, 0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99, 0.995}) {
                t.rows.push_back({q, num_cell(dist.quantile(q))});
            }
            out.tables.push_back(std::move(t));
        }

        std::vector<std::string> dist_headers;
        for (std::size_t i = 0; i < members.size(); ++i) dist_headers.push_back("Dist. " + std::to_string(i + 1));
        const auto legend = [&](TableOutput& t) {
            for (std::size_t i = 0; i < members.size(); ++i) t.footnotes.push_back(dist_headers[i] + ": " + members[i].label);
        };
        if (request.output_enabled("cumulative", many_x)) {
            TableOutput t;
            t.key = "cumulative";
            t.title = "Cumulative Distribution - " + dist_label;
            t.headers = {"Quantity", "Variable"};
            append(t.headers, dist_headers);
            const auto add = [&](const std::string& what, auto&& value) {
                for (double x : *xs_res) {
                    t.rows.push_back({what, x});
                    for (const auto& m : members) t.rows.back().push_back(num_cell(value(m.f, x)));
                }
            };
            add("Lower Tail Area (<)", [&](const DistFunctions& f, double x) { return discrete ? f.cdf(std::ceil(x) - 1.0) : f.cdf(x); });
            add(discrete ? "Probability Mass (=)" : "Probability Density",
                [&](const DistFunctions& f, double x) { return discrete && x != std::floor(x) ? 0.0 : f.pdf(x); });
            add("Upper Tail Area (>)", [](const DistFunctions& f, double x) { return f.sf(x); });
            legend(t);
            out.tables.push_back(std::move(t));
        }
        if (request.output_enabled("inverse_cdf", many_p)) {
            TableOutput t;
            t.key = "inverse_cdf";
            t.title = "Inverse CDF - " + dist_label;
            t.headers = {"CDF"};
            append(t.headers, dist_headers);
            for (double q : *ps_res) {
                t.rows.push_back({q});
                for (const auto& m : members) t.rows.back().push_back(num_cell(m.f.quantile(q)));
            }
            legend(t);
            out.tables.push_back(std::move(t));
        }
        {
            const int size = std::clamp(request.option_int("random_size", 100), 1, 1000000);
            std::mt19937_64 rng(static_cast<std::uint64_t>(std::max(1, request.option_int("seed", 12345))));
            TableOutput t;
            t.key = "random_numbers";
            t.title = "Random Numbers - " + dist_label;
            t.headers = {"Distribution", "Count", "Average", "Standard Deviation", "Minimum", "Maximum"};
            for (std::size_t j = 0; j < members.size(); ++j) {
                std::vector<double> v(static_cast<std::size_t>(size));
                double mean = 0.0, ss = 0.0, lo = kInfinity, hi = -kInfinity;
                std::int64_t count = 0;
                for (std::size_t i = 0; i < v.size(); ++i) {
                    if (i % 256 == 0) job.throw_if_cancelled();
                    if (i >= 10 && count == 0) {  // the quantiles of this distribution cannot be computed
                        std::fill(v.begin() + static_cast<std::ptrdiff_t>(i), v.end(), std::numeric_limits<double>::quiet_NaN());
                        break;
                    }
                    v[i] = members[j].f.quantile(uniform01(rng));
                    if (!std::isfinite(v[i])) {
                        v[i] = std::numeric_limits<double>::quiet_NaN();
                        continue;
                    }
                    const double d = v[i] - mean;
                    mean += d / static_cast<double>(++count);
                    ss += d * (v[i] - mean);
                    lo = std::min(lo, v[i]);
                    hi = std::max(hi, v[i]);
                }
                if (count < size) out.warnings.push_back(std::to_string(size - count) + " random numbers of " + dist_headers[j] + " could not be computed.");
                const CellValue blank = std::monostate{};
                t.rows.push_back({dist_headers[j] + " (" + members[j].label + ")", count, count > 0 ? num_cell(mean) : blank,
                                  count > 1 ? num_cell(std::sqrt(ss / static_cast<double>(count - 1))) : blank,
                                  count > 0 ? num_cell(lo) : blank, count > 0 ? num_cell(hi) : blank});
                out.saveable_columns.push_back({random_key(j), st::model::Column::make_numeric("RAND" + std::to_string(j + 1), std::move(v))});
            }
            t.footnotes.push_back("Generated by the inverse transformation method. Save the results to place the numbers in the datasheet.");
            if (request.output_enabled("random_numbers", false)) out.tables.push_back(std::move(t));
        }

        // Curve range
        double xlo = dist.quantile(0.001);
        double xhi = dist.quantile(0.999);
        if (!std::isfinite(xlo) || !std::isfinite(xhi) || xhi <= xlo) {
            xlo = std::isfinite(xlo) ? xlo - 1.0 : -4.0;
            xhi = std::max(4.0, xlo + 2.0);
        }
        if (info.kind == st::math::DistKind::Cauchy) {
            xlo = params[0] - 10.0 * params[1];
            xhi = params[0] + 10.0 * params[1];
        }
        const std::string label = dist_label + " (" + describe_params(info, params) + ")";
        for (std::size_t j = 1; j < members.size(); ++j) {  // room for every distribution
            const auto& m = members[j];
            const bool cauchy = info.kind == st::math::DistKind::Cauchy;
            const double lo = cauchy ? m.params[0] - 10.0 * m.params[1] : m.f.quantile(0.001);
            const double hi = cauchy ? m.params[0] + 10.0 * m.params[1] : m.f.quantile(0.999);
            if (std::isfinite(lo)) xlo = std::min(xlo, lo);
            if (std::isfinite(hi)) xhi = std::max(xhi, hi);
        }
        const auto member_curves = [&](PlotSpec& p, const std::string& what, std::size_t first) {
            for (std::size_t j = first; j < members.size(); ++j) {
                std::vector<double> cx, cy;
                const double lo = discrete ? std::floor(xlo) : xlo;
                const double stride = discrete ? std::max(1.0, std::ceil((xhi - lo) / 200.0)) : (xhi - xlo) / 200.0;
                for (int i = 0; i <= 200; ++i) {
                    const double x = lo + i * stride;
                    if (discrete && (x > std::ceil(xhi) || (!cx.empty() && x == cx.back()))) break;
                    const double y = function_value(what, members[j].f, x, discrete);
                    if (!std::isfinite(y)) continue;
                    cx.push_back(x);
                    cy.push_back(y);
                }
                p.series.push_back(curve(members[j].label, std::move(cx), std::move(cy), palette_color(j)));
            }
        };
        const auto name_first = [&](PlotSpec& p) {  // with one distribution the plots keep their simple names
            if (!many) return;
            p.series.front().name = members.front().label;
            p.series.front().color = palette_color(0);
        };

        if (request.output_enabled("pdf_plot")) {
            PlotSpec p;
            p.key = "pdf_plot";
            p.title = label + (discrete ? " PMF" : " PDF");
            p.kind = discrete ? PlotKind::Bar : PlotKind::Line;
            p.x_label = "x";
            p.y_label = discrete ? "P(X = x)" : "Density";
            PlotSeries s;
            s.name = dist_label;
            s.kind = discrete ? PlotKind::Bar : PlotKind::Line;
            if (discrete) {
                const double lo = std::floor(xlo);
                const double hi = std::ceil(xhi);
                const double stride = std::max(1.0, std::ceil((hi - lo) / 200.0));
                for (int i = 0; i <= 200; ++i) {
                    const double k = lo + static_cast<double>(i) * stride;
                    // Beyond 2^53 neighbouring integers coincide.
                    if (k > hi || (!s.x.empty() && k == s.x.back())) break;
                    s.x.push_back(k);
                    s.y.push_back(dist.pdf(k));
                }
            } else {
                for (int i = 0; i < 150; ++i) {
                    const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 149.0;
                    const double d = dist.pdf(x);
                    if (!std::isfinite(d)) continue;  // density unbounded at the end of the support
                    s.x.push_back(x);
                    s.y.push_back(d);
                }
                s.show_markers = false;
                s.show_line = true;
            }
            s.color = palette_color(0);
            p.series.push_back(std::move(s));
            name_first(p);
            if (many) p.title = dist_label + (discrete ? " PMF" : " PDF");
            const std::string shading = to_lower_ascii(request.option_str("shading", "None"));
            if (shading != "none") {
                const double a = request.option_double("shade_lower", 0.0), b = request.option_double("shade_upper", 1.0);
                const bool below = shading == "below" || shading == "beyond", above = shading == "above" || shading == "beyond", between = shading == "between";
                if (!below && !above && !between) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument, "shading must be None, Below, Above, Between or Beyond");
                }
                if (discrete || many) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Shading is available for a single continuous distribution");
                }
                if (!std::isfinite(a) || !std::isfinite(b) || (shading != "below" && shading != "above" && !(a < b))) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument, "The lower shading limit must be less than the upper limit");
                }
                const auto shade = [&](double from, double to) {
                    from = std::max(from, xlo);
                    to = std::min(to, xhi);
                    if (!(from < to)) return;
                    PlotSeries area = curve(p.series.size() == 1 ? "Shaded area" : "", {}, {}, "#94A3B8");
                    for (int i = 0; i <= 150; ++i) {
                        const double x = from + (to - from) * i / 150.0, d = dist.pdf(x);
                        if (!std::isfinite(d)) continue;
                        area.x.push_back(x);
                        area.y.push_back(d);
                        area.lower.push_back(0.0);
                        area.upper.push_back(d);
                    }
                    p.series.push_back(std::move(area));
                };
                double area = 0.0;
                if (below) {
                    shade(xlo, a);
                    area += dist.cdf(a);
                }
                if (between) {
                    shade(a, b);
                    area += dist.cdf(b) - dist.cdf(a);
                }
                if (above) {
                    shade(b, xhi);
                    area += dist.sf(b);
                }
                p.subtitle = "Probability = " + fmt_num(area);
                out.scalars["shaded_probability"] = area;
            }
            member_curves(p, "PDF", 1);
            p.ref_lines.push_back({false, x_eval, "x", "#DC2626", "dash"});
            out.plots.push_back(std::move(p));
        }

        if (request.output_enabled("cdf_plot")) {
            PlotSpec p;
            p.key = "cdf_plot";
            p.title = dist_label + " CDF";
            p.kind = PlotKind::Line;
            p.x_label = "x";
            p.y_label = "F(x)";
            PlotSeries s;
            s.name = "CDF";
            s.kind = PlotKind::Line;
            for (int i = 0; i < 120; ++i) {
                const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 119.0;
                s.x.push_back(x);
                s.y.push_back(dist.cdf(x));
            }
            s.show_markers = false;
            s.show_line = true;
            s.color = palette_color(2);
            p.series.push_back(std::move(s));
            name_first(p);
            member_curves(p, "CDF", 1);
            p.ref_lines.push_back({true, prob, "p", "#DC2626", "dash"});
            out.plots.push_back(std::move(p));
        }
        const auto function_plot = [&](const char* key, const char* what, const std::string& name) {
            if (!request.output_enabled(key, false)) return;
            PlotSpec p;
            p.key = key;
            p.title = dist_label + " " + name;
            p.kind = PlotKind::Line;
            p.x_label = "x";
            p.y_label = name;
            member_curves(p, what, 0);
            out.plots.push_back(std::move(p));
        };
        function_plot("survivor_plot", "Survivor", "Survival Probability");
        function_plot("log_survivor_plot", "LogSurvivor", "Log Survival Probability");
        function_plot("hazard_plot", "Hazard", "Hazard");

        out.analysis_summary = label + ": F(" + fmt_num(x_eval) + ") = " +
                               fmt_num(cdf_v) + ", F^-1(" + fmt_num(prob) + ") = " + fmt_num(inv_v) + ".";
        return out;
    }

private:
    static constexpr double kInfinity = std::numeric_limits<double>::infinity();
    static std::string random_key(std::size_t i) { return i == 0 ? "random" : "random_" + std::to_string(i + 1); }
};

// =============================================================================
//  20. SAMPDIST — Sampling Distributions (tail areas and critical values)
// =============================================================================
class SampDistProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "SAMPDIST",
            "Sampling Distributions",
            "Describe/Probability Distributions/Sampling Distributions",
            "Describe",
            "Computes areas under, and critical values of, the normal, Student's t, chi-squared and F distributions.",
            "Sampling Distributions.md",
            {"sampling", "tail-area", "critical-value", "normal", "t", "chi2", "f"},
            {"SAMPLINGDIST"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"distribution", "Distribution", OptionKind::Enum, "Normal", 0.0, 0.0, false,
             {"Normal", "StudentT", "ChiSquared", "FisherF"}, "Sampling distribution"},
            {"mean", "Mean (Normal)", OptionKind::Double, 10.0, 0.0, 0.0, false, {}, "Mean of the normal distribution"},
            {"stddev", "Sigma (Normal)", OptionKind::Double, 2.0, 0.0, 0.0, false, {}, "Standard deviation of the normal distribution"},
            {"df1", "Degrees of freedom", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Degrees of freedom (numerator for F); blank = 5 for t and chi-squared, 1 for F"},
            {"df2", "Denominator d.f. (F)", OptionKind::Double, 10.0, 0.0, 0.0, false, {}, "Denominator degrees of freedom of F"},
            {"calculate", "Calculate", OptionKind::Enum, "AreaBetweenLimits", 0.0, 0.0, false,
             {"AreaBelowLower", "AreaAboveUpper", "AreaBetweenLimits", "AreaBeyondLimits",
              "LowerCriticalValue", "UpperCriticalValue", "CriticalValuesContaining", "CriticalValuesExcluding"},
             "Area for the given limits, or critical value(s) for the given area"},
            {"lower_limit", "Lower limit", OptionKind::Double, 8.0, 0.0, 0.0, false, {}, "Used by the area calculations"},
            {"upper_limit", "Upper limit", OptionKind::Double, 11.0, 0.0, 0.0, false, {}, "Used by the area calculations"},
            {"area", "Area", OptionKind::Double, 0.05, 0.0, 1.0, true, {}, "Used by the critical value calculations"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Sampling Distribution Summary", OutputKind::Table, true, {}},
            {"plot", "Density Function", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& /*databook*/,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        using st::core::ErrorCode;
        using st::core::make_error;
        using st::math::DistKind;
        if (job.is_cancelled()) return make_error(ErrorCode::Cancelled, "Cancelled");
        const std::string dist_name = request.option_str("distribution", "Normal");
        const auto dk = parse_dist_kind(dist_name);
        if (dk != DistKind::Normal && dk != DistKind::StudentT && dk != DistKind::ChiSquared && dk != DistKind::FisherF) {
            return make_error(ErrorCode::InvalidArgument, "distribution must be Normal, StudentT, ChiSquared or FisherF");
        }
        const DistInfo& info = dist_info(*dk);
        const bool normal = (dk == DistKind::Normal);
        const auto params_res = resolve_params(
            info, {normal ? request.option_double("mean", 10.0) : optional_double(request, "df1"),
                   normal ? request.option_double("stddev", 2.0) : request.option_double("df2", 10.0), std::nullopt, std::nullopt});
        if (!params_res) return params_res.error();
        const auto& params = *params_res;

        const std::string calc = to_lower_ascii(request.option_str("calculate", "AreaBetweenLimits"));
        const double lower = request.option_double("lower_limit", 8.0);
        const double upper = request.option_double("upper_limit", 11.0);
        const double given_area = request.option_double("area", 0.05);

        const auto [pdf, cdf, sf, quantile] = make_dist_functions(info, params);
        std::optional<double> lo, hi;  // limits or critical values, as applicable
        double area = given_area;
        std::string what;
        bool find_area = true;
        if (calc == "areabelowlower") {
            what = "Area below lower limit";
            lo = lower;
        } else if (calc == "areaaboveupper") {
            what = "Area above upper limit";
            hi = upper;
        } else if (calc == "areabetweenlimits") {
            what = "Area between limits";
            lo = lower;
            hi = upper;
        } else if (calc == "areabeyondlimits") {
            what = "Area beyond limits";
            lo = lower;
            hi = upper;
        } else {
            find_area = false;
            if (!(area > 0.0 && area < 1.0)) return make_error(ErrorCode::InvalidArgument, "area must be between 0 and 1");
            if (calc == "lowercriticalvalue") {
                what = "Lower critical value";
                lo = quantile(area);
            } else if (calc == "uppercriticalvalue") {
                what = "Upper critical value";
                hi = quantile(1.0 - area);
            } else if (calc == "criticalvaluescontaining") {
                what = "Critical values containing area";
                lo = quantile(0.5 * (1.0 - area));
                hi = quantile(0.5 * (1.0 + area));
            } else if (calc == "criticalvaluesexcluding") {
                what = "Critical values excluding area";
                lo = quantile(0.5 * area);
                hi = quantile(1.0 - 0.5 * area);
            } else {
                return make_error(ErrorCode::InvalidArgument, "Unknown calculation: " + request.option_str("calculate"));
            }
        }
        if ((lo && !std::isfinite(*lo)) || (hi && !std::isfinite(*hi))) {
            return make_error(ErrorCode::InvalidArgument, find_area ? "The limits must be finite numbers"
                                                                    : "The critical value is too large to compute");
        }
        if (find_area) {
            if (lo && hi) {
                if (*lo > *hi) return make_error(ErrorCode::InvalidArgument, "The lower limit must not exceed the upper limit");
                const double beyond = cdf(*lo) + sf(*hi);
                // Difference of the smaller tails, to keep precision far from the centre.
                const double between = sf(*lo) < 0.5 ? sf(*lo) - sf(*hi) : cdf(*hi) - cdf(*lo);
                area = calc == "areabetweenlimits" ? between : beyond;
            } else {
                area = lo ? cdf(*lo) : sf(*hi);
            }
            if (!std::isfinite(area)) return make_error(ErrorCode::InvalidArgument, "The area cannot be computed for these parameters");
        }

        ProcedureOutput out;
        out.procedure_id = "SAMPDIST";
        const std::string label = dist_kind_label(*dk) + " (" + describe_params(info, params) + ")";
        out.title = "Sampling Distributions - " + label;
        out.scalars["area"] = area;
        if (lo) out.scalars["lower"] = *lo;
        if (hi) out.scalars["upper"] = *hi;

        if (request.output_enabled("summary")) {
            TableOutput t;
            t.key = "summary";
            t.title = "Sampling Distributions";
            t.headers = {"Quantity", "Value"};
            t.rows.push_back({"Distribution", dist_kind_label(*dk)});
            for (std::size_t i = 0; i < params.size(); ++i) t.rows.push_back({info.params[i].name, params[i]});
            t.rows.push_back({"Calculation", what});
            if (lo) t.rows.push_back({find_area ? "Lower limit" : "Lower critical value", *lo});
            if (hi) t.rows.push_back({find_area ? "Upper limit" : "Upper critical value", *hi});
            t.rows.push_back({"Area (probability)", area});
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("plot")) {
            double xlo = quantile(0.0005);
            double xhi = quantile(0.9995);
            if (lo) xlo = std::min(xlo, *lo);
            if (hi) xhi = std::max(xhi, *hi);
            if (std::isfinite(xlo) && std::isfinite(xhi) && xhi > xlo) {
                PlotSpec p;
                p.key = "plot";
                p.title = label;
                p.kind = PlotKind::Line;
                p.x_label = "X";
                p.y_label = "Density";
                PlotSeries s;
                s.name = "Density";
                s.kind = PlotKind::Line;
                for (int i = 0; i <= 200; ++i) {
                    const double x = xlo + (xhi - xlo) * static_cast<double>(i) / 200.0;
                    const double d = pdf(x);
                    if (!std::isfinite(d)) continue;
                    s.x.push_back(x);
                    s.y.push_back(d);
                }
                s.show_markers = false;
                s.show_line = true;
                s.color = palette_color(0);
                p.series.push_back(std::move(s));
                if (lo) p.ref_lines.push_back({false, *lo, "Lower", "#DC2626", "dash"});
                if (hi) p.ref_lines.push_back({false, *hi, "Upper", "#DC2626", "dash"});
                out.plots.push_back(std::move(p));
            }
        }

        out.analysis_summary = label + ": " + what + " = " +
                               (find_area ? fmt_num(area)
                                          : (lo ? fmt_num(*lo) : std::string()) + (lo && hi ? ", " : "") +
                                                (hi ? fmt_num(*hi) : std::string()) + " (area " + fmt_num(area) + ")") + ".";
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
            "Converts among Z-score, defects per million, percent defective, yield, Cpk and sigma level, or computes them from counts of defects.",
            "Six Sigma Calculator.md",
            {"sixsigma", "dpm", "dpmo", "dpu", "yield", "cpk", "sigma-level"},
            {"DPMO", "SIGMACALC"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"metric", "Input", OptionKind::Enum, "ZScore", 0.0, 0.0, false,
             {"ZScore", "DPM", "DefectsPct", "YieldPct", "Cpk", "SigmaLevel", "DefectCounts"},
             "Quality index supplied; DefectCounts uses units, opportunities and defects"},
            {"value", "Value of the input", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Blank = Z 4.5, DPM 10, Defects 0.01%, Yield 99.99%, Cpk 1.5, Sigma level 6"},
            {"z_shift", "Sigma shift", OptionKind::Double, 1.5, 0.0, 10.0, true, {}, "Assumed long-term shift of the mean, in sigmas"},
            {"specifications", "Specifications", OptionKind::Enum, "TwoSided", 0.0, 0.0, false,
             {"TwoSided", "LowerOnly", "UpperOnly"}, "Type of specification limits"},
            {"units", "Units inspected", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "DefectCounts only"},
            {"opportunities", "Opportunities per unit", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "DefectCounts only; blank = 1"},
            {"defects", "Defects observed", OptionKind::Double, nullptr, 0.0, 0.0, false, {}, "DefectCounts only"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"metrics", "Six Sigma Indices", OutputKind::Table, true, {}},
            {"benchmark", "Sigma Level Benchmark Table", OutputKind::Table, true, {}},
            {"yield_plot", "Yield Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& /*databook*/,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        using st::core::ErrorCode;
        const auto invalid = [](const std::string& msg) { return st::core::make_error(ErrorCode::InvalidArgument, msg); };
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        const std::string metric = to_lower_ascii(request.option_str("metric", "ZScore"));
        const std::string specs = to_lower_ascii(request.option_str("specifications", "TwoSided"));
        const double shift = request.option_double("z_shift", 1.5);
        if (!(shift >= 0.0 && shift <= 10.0)) return invalid("The sigma shift must be between 0 and 10");
        const bool two_sided = (specs == "twosided");
        if (!two_sided && specs != "loweronly" && specs != "upperonly") {
            return invalid("specifications must be TwoSided, LowerOnly or UpperOnly");
        }
        const auto value = optional_double(request, "value");
        const auto units = optional_double(request, "units");
        const auto opps = optional_double(request, "opportunities");
        const auto defects = optional_double(request, "defects");
        const bool counts = (metric == "defectcounts");
        if (!counts && (units || opps || defects)) {
            return invalid("units, opportunities and defects are only used with metric = DefectCounts");
        }
        if (counts && value) return invalid("value is not used with metric = DefectCounts");

        // Fraction defective when the nearest limit is z sigmas away. With two limits the mean has
        // shifted from the centre, so the far limit is z + 2 * shift away.
        const auto defective = [&](double z) {
            const double near_tail = dist_sf(st::math::DistKind::Normal, z, {0.0, 1.0});
            return two_sided ? near_tail + dist_sf(st::math::DistKind::Normal, z + 2.0 * shift, {0.0, 1.0}) : near_tail;
        };
        const auto z_from_p = [&](double p) {
            double lo = -40.0, hi = 40.0;  // defective() is decreasing
            for (int i = 0; i < 200 && hi - lo > 1e-13; ++i) {
                const double mid = 0.5 * (lo + hi);
                (defective(mid) > p ? lo : hi) = mid;
            }
            return 0.5 * (lo + hi);
        };

        double z = std::numeric_limits<double>::quiet_NaN();
        double p = z;  // fraction defective
        double total = 0.0;
        std::string input_text;
        if (counts) {
            if (!units || !defects) return invalid("DefectCounts requires units and defects");
            const double per_unit = opps.value_or(1.0);
            if (!(*units >= 1.0 && *units <= 1e15) || !(per_unit >= 1.0 && per_unit <= 1e15)) {
                return invalid("units and opportunities must be at least 1");
            }
            total = *units * per_unit;
            if (!(*defects >= 0.0)) return invalid("defects must not be negative");
            if (*defects > total) return invalid("There cannot be more defects than opportunities (units x opportunities)");
            p = *defects / total;
            input_text = fmt_num(*defects, 10) + " defects in " + fmt_num(total, 10) + " opportunities";
        } else {
            struct Metric { const char* key; const char* label; double def; };
            static constexpr Metric kMetrics[] = {
                {"zscore", "Z-Score", 4.5}, {"dpm", "DPM", 10.0}, {"defectspct", "Defects (%)", 0.01},
                {"yieldpct", "Yield (%)", 99.99}, {"cpk", "Cpk", 1.5}, {"sigmalevel", "Sigma level", 6.0}};
            const auto* m = std::find_if(std::begin(kMetrics), std::end(kMetrics), [&](const Metric& c) { return metric == c.key; });
            if (m == std::end(kMetrics)) return invalid("Unknown input metric: " + request.option_str("metric"));
            const double v = value.value_or(m->def);
            if (!std::isfinite(v)) return invalid("value must be a finite number");
            input_text = std::string(m->label) + " = " + fmt_num(v);
            if (metric == "zscore") z = v;
            else if (metric == "cpk") z = 3.0 * v;
            else if (metric == "sigmalevel") z = v - shift;
            else if (metric == "dpm") p = v / 1e6;
            else if (metric == "defectspct") p = v / 100.0;
            else p = (100.0 - v) / 100.0;
        }
        if (std::isnan(z)) {
            if (!(p >= 0.0 && p <= 1.0)) return invalid(input_text + " is outside the possible range");
            // No (or nothing but) defects: the indices have no finite value.
            z = p == 0.0 ? std::numeric_limits<double>::infinity()
                : p == 1.0 ? -std::numeric_limits<double>::infinity() : z_from_p(p);
        } else {
            if (std::abs(z) > 37.0) return invalid(input_text + " is outside the range that can be converted");
            p = defective(z);
        }

        ProcedureOutput out;
        out.procedure_id = "SIXSIGMA";
        out.title = "Six Sigma Calculator";
        const auto cell = [](double v) { return std::isfinite(v) ? CellValue{v} : CellValue{std::string(v > 0 ? "infinite" : "-infinite")}; };
        out.scalars["dpm"] = p * 1e6;
        out.scalars["dpmo"] = p * 1e6;
        out.scalars["defects_pct"] = p * 100.0;
        out.scalars["yield"] = 1.0 - p;
        out.scalars["yield_pct"] = (1.0 - p) * 100.0;
        if (std::isfinite(z)) {
            out.scalars["z_score"] = z;
            out.scalars["cpk"] = z / 3.0;
            out.scalars["sigma_level"] = z + shift;
        } else {
            out.warnings.push_back("Z-score, Cpk and sigma level have no finite value when the observed fraction defective is " +
                                   std::string(p == 0.0 ? "0" : "1") + ".");
        }

        if (request.output_enabled("metrics")) {
            TableOutput t;
            t.key = "metrics";
            t.title = "Six Sigma Indices";
            t.headers = {"Index", "Value"};
            t.rows = {
                {"Z-Score", cell(z)},
                {"DPM (defects per million)", p * 1e6},
                {"Defects (%)", p * 100.0},
                {"Yield (%)", (1.0 - p) * 100.0},
                {"Cpk", cell(z / 3.0)},
                {"Sigma level", cell(z + shift)}
            };
            t.footnotes.push_back("Input: " + input_text + "; sigma shift = " + fmt_num(shift) + "; " +
                                  (two_sided ? "two-sided" : "one-sided") + " specifications.");
            if (counts) {
                const double dpu = *defects / *units;
                out.scalars["dpu"] = dpu;
                out.scalars["dpo"] = p;
                out.scalars["rty"] = std::exp(-dpu);
                t.rows.push_back({"DPU (defects per unit)", dpu});
                t.rows.push_back({"DPO (defects per opportunity)", p});
                t.rows.push_back({"Defect-free units, exp(-DPU) (%)", 100.0 * std::exp(-dpu)});
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("benchmark")) {
            TableOutput t;
            t.key = "benchmark";
            t.title = "Reference Sigma Levels (sigma shift = " + fmt_num(shift, 3) + ")";
            t.headers = {"Sigma Level", "DPM", "Yield (%)"};
            for (double sig : {2.0, 3.0, 4.0, 5.0, 6.0}) {
                const double d = defective(sig - shift);
                t.rows.push_back({sig, d * 1e6, (1.0 - d) * 100.0});
            }
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("yield_plot") && std::isfinite(z)) {
            // Units: sigmas from nominal. The mean sits one shift towards the nearest limit.
            const double limit = z + shift;
            const double sign = specs == "loweronly" ? -1.0 : 1.0;
            const double mean = sign * shift;
            const double a = std::min({mean - 4.0, sign * limit, two_sided ? -limit : 0.0}) - 0.5;
            const double b = std::max({mean + 4.0, sign * limit, two_sided ? limit : 0.0}) + 0.5;
            PlotSpec pl;
            pl.key = "yield_plot";
            pl.title = "Yield Plot (yield = " + fmt_num((1.0 - p) * 100.0) + "%)";
            pl.kind = PlotKind::Line;
            pl.x_label = "Sigmas from nominal";
            pl.y_label = "Density";
            PlotSeries s;
            s.name = "Shifted process";
            s.kind = PlotKind::Line;
            for (int i = 0; i <= 200; ++i) {
                const double x = a + (b - a) * static_cast<double>(i) / 200.0;
                s.x.push_back(x);
                s.y.push_back(st::math::normal_pdf(x, mean, 1.0));
            }
            s.show_markers = false;
            s.show_line = true;
            s.color = palette_color(0);
            pl.series.push_back(std::move(s));
            pl.ref_lines.push_back({false, 0.0, "NOM", "#16A34A", "dot"});
            if (two_sided || specs == "loweronly") pl.ref_lines.push_back({false, -limit, "LSL", "#DC2626", "dash"});
            if (two_sided || specs == "upperonly") pl.ref_lines.push_back({false, limit, "USL", "#DC2626", "dash"});
            out.plots.push_back(std::move(pl));
        }

        out.analysis_summary = input_text + ": DPM = " + fmt_num(p * 1e6) + ", yield = " + fmt_num((1.0 - p) * 100.0) + "%" +
                               (std::isfinite(z) ? ", Cpk = " + fmt_num(z / 3.0) + ", sigma level = " + fmt_num(z + shift, 4)
                                                 : std::string()) + ".";
        return out;
    }
};

}  // namespace

void register_calc_describe_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<ProbDistProcedure>());
    registry.register_procedure(std::make_shared<SampDistProcedure>());
    registry.register_procedure(std::make_shared<SixSigmaProcedure>());
}

}  // namespace st::proc
