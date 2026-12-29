// =============================================================================
//  proc_mixture.cpp — MIXTURE_UNIV, MIXTURE_BIV, MIXTURE_NONNORM
// =============================================================================

#include "describe_fitpanes.hpp"
#include "describe_gof.hpp"
#include "describe_mixture.hpp"

#include "st/engine/registry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

namespace st::proc {

using namespace st::engine;
using namespace st::proc::detail;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

std::vector<OptionSpec> mixture_options(int max_iter, double max_iter_limit, const char* tolerance_help) {
    return {
        {"max_iter", "Maximum EM iterations", OptionKind::Int, max_iter, 10.0, max_iter_limit, true, {},
         "Max EM iterations; 10 times as many are allowed for more than 2 components"},
        {"components", "Number of components", OptionKind::Int, 2, 1.0, static_cast<double>(kMaxMixtureComponents), true, {},
         "Number of distributions in the mixture"},
        {"max_components", "Model comparisons up to", OptionKind::Int, 4, 1.0, static_cast<double>(kMaxMixtureComponents), true, {},
         "Largest number of components in the Model Comparisons table"},
        {"init_method", "Initialization method", OptionKind::Enum, "Auto", 0.0, 0.0, false, {"Auto", "RndEM", "emEM", "KMeans"},
         "Auto combines quantile, k-means and random starts; the best solution without a collapsed component is kept"},
        {"seed", "Random seed", OptionKind::Int, 12345, 1.0, 2147483647.0, true, {}, "Seed of the random starting values"},
        {"tolerance", "Estimation tolerance", OptionKind::Double, nullptr, 1e-14, 0.01, true, {}, tolerance_help}};
}

MixOptions read_mix_options(const ProcedureRequest& request, int max_iter, double tol) {
    MixOptions o;
    o.components = request.option_int("components", 2);
    // With more than 2 components the likelihood climbs slowly: a small step does not yet mean convergence.
    o.max_iter = request.option_int("max_iter", max_iter) * (o.components > 2 ? 10 : 1);
    o.tol = optional_double(request, "tolerance").value_or(o.components > 2 ? 1e-9 : tol);
    const std::string init = to_lower_ascii(request.option_str("init_method", "Auto"));
    o.init = init == "rndem"    ? MixInit::RndEM
             : init == "emem"   ? MixInit::EmEM
             : init == "kmeans" ? MixInit::KMeans
                                : MixInit::Auto;
    o.seed = static_cast<std::uint64_t>(std::max(1, request.option_int("seed", 12345)));
    return o;
}

// The comparison table must not depend on max_iter: a small limit would rank unfinished fits.
MixOptions comparison_options(MixOptions o, int k, std::size_t n) {
    o.components = k;
    o.tol = std::min(o.tol, 1e-10);
    o.max_iter = std::max(o.max_iter, n > 5000 ? 300 : 3000);
    return o;
}

struct Criteria {
    double aic, bic, clc;
};

Criteria criteria(const MixQualityReport& f, int params, double n) {
    const double d = -2.0 * f.log_likelihood;
    return {d + 2.0 * params, d + params * std::log(n), d + 2.0 * f.entropy};
}

void warn(ProcedureOutput& out, const std::string& warning) {
    if (warning.empty()) return;
    out.warnings.push_back(warning);
    out.alert_status = "warning";
}

std::string starts_note(const MixQualityReport& f) {
    std::string s = "Best of " + std::to_string(f.starts) + " starts.";
    if (f.starts_collapsed > 0) {
        s += " " + std::to_string(f.starts_collapsed) + " of them collapsed onto a few nearly identical values" +
             (f.quality == MixQuality::Collapsed ? "." : " and were rejected.");
    }
    return s;
}

const char* model_note(const MixQualityReport& f) {
    if (!f.converged) return "not converged";
    if (f.quality == MixQuality::Collapsed) return "degenerate";
    if (f.quality == MixQuality::TinyComponent) return "component with 2-3 values";
    return "";
}

TableOutput comparison_table() {
    TableOutput t;
    t.key = "model_comparison";
    t.title = "Model Comparisons";
    t.headers = {"Distribution", "Components", "Params", "Log-Likelihood", "AIC", "BIC", "CLC", "Note"};
    t.footnotes.push_back("CLC = classification likelihood criterion: -2 ln L plus twice the entropy of the component memberships. "
                          "Smaller values of AIC, BIC and CLC are better.");
    return t;
}

// Percentage of each group assigned to each component.
struct Groups {
    std::vector<std::string> levels;
    std::vector<int> index;  // per observation; -1 = missing
};

st::core::Result<Groups> read_groups(const st::model::DataBook& databook, const ProcedureRequest& request,
                                     const std::vector<std::size_t>& rows) {
    Groups g;
    const std::string name = request.input_str("Group");
    if (name.empty()) return g;
    const auto cat = extract_category_column(databook, request, name);
    if (!cat) return cat.error();
    g.levels = cat->levels;
    g.index.assign(rows.size(), -1);
    std::map<std::size_t, int> by_row;
    for (std::size_t i = 0; i < cat->values.size(); ++i) {
        const auto it = std::find(g.levels.begin(), g.levels.end(), cat->values[i]);
        by_row[cat->row_indices[i]] = static_cast<int>(it - g.levels.begin());
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (const auto it = by_row.find(rows[i]); it != by_row.end()) g.index[i] = it->second;
    }
    return g;
}

InputFieldSpec group_input() {
    return {"Group", "(Group)", InputKind::AnyColumn, false, "Optional groups to compare with the component assignments", ""};
}

// Component assignments: percentages by group, the list of rows and the saved column.
void add_assignments(ProcedureOutput& out, const ProcedureRequest& request, const std::vector<std::size_t>& component,
                     const std::vector<std::size_t>& rows, std::size_t total_rows, std::size_t k, const Groups& groups,
                     const std::vector<std::string>& value_names, const std::vector<const std::vector<double>*>& values) {
    const std::size_t n = component.size();
    if (request.output_enabled("assignment_summary")) {
        TableOutput t;
        t.key = "assignment_summary";
        t.title = "Component Assignments (percent of observations)";
        t.headers = {"Group", "Count"};
        for (std::size_t j = 0; j < k; ++j) t.headers.push_back("Component " + std::to_string(j + 1));
        const auto add = [&](const std::string& label, int level) {
            std::vector<std::int64_t> count(k, 0);
            std::int64_t total = 0;
            for (std::size_t i = 0; i < n; ++i) {
                if (level >= 0 && groups.index[i] != level) continue;
                ++count[component[i]];
                ++total;
            }
            std::vector<CellValue> r{label, total};
            for (auto c : count) r.push_back(num_cell(total > 0 ? 100.0 * static_cast<double>(c) / static_cast<double>(total) : kNaN));
            t.rows.push_back(std::move(r));
        };
        for (std::size_t g = 0; g < groups.levels.size(); ++g) add(groups.levels[g], static_cast<int>(g));
        add("All", -1);
        t.footnotes.push_back("Each observation is assigned to the component with the largest weighted density.");
        out.tables.push_back(std::move(t));
    }
    if (request.output_enabled("assignments", false)) {
        TableOutput t;
        t.key = "assignments";
        t.title = "Component Assignments by Row";
        t.headers = {"Row"};
        for (const auto& v : value_names) t.headers.push_back(v);
        if (!groups.levels.empty()) t.headers.push_back("Group");
        t.headers.push_back("Component");
        for (std::size_t i = 0; i < n; ++i) {
            std::vector<CellValue> r{static_cast<std::int64_t>(rows[i] + 1)};
            for (const auto* v : values) r.push_back((*v)[i]);
            if (!groups.levels.empty()) {
                if (groups.index[i] < 0) r.push_back(std::monostate{});
                else r.push_back(groups.levels[static_cast<std::size_t>(groups.index[i])]);
            }
            r.push_back(static_cast<std::int64_t>(component[i] + 1));
            t.rows.push_back(std::move(r));
        }
        out.tables.push_back(std::move(t));
    }
    std::vector<double> full(total_rows, kNaN);
    for (std::size_t i = 0; i < n; ++i) full[rows[i]] = static_cast<double>(component[i] + 1);
    out.saveable_columns.push_back({"component", st::model::Column::make_numeric("COMPONENT", std::move(full))});
}

SaveItemSpec component_save_item() {
    return {"component", "Component assignments", "COMPONENT", "Component with the largest weighted density, for each row"};
}

PlotSeries density_histogram(const std::vector<double>& sorted) {
    const auto hist = st::math::compute_histogram(sorted, 0);
    const double inv_area = (hist.bin_width > 0.0) ? 1.0 / (static_cast<double>(sorted.size()) * hist.bin_width) : 1.0;
    PlotSeries hs;
    hs.name = "Histogram";
    hs.kind = PlotKind::Histogram;
    hs.x = hist.midpoints;
    for (std::size_t c : hist.counts) hs.y.push_back(static_cast<double>(c) * inv_area);
    hs.lower.assign(hist.edges.begin(), hist.edges.end() - 1);
    hs.upper.assign(hist.edges.begin() + 1, hist.edges.end());
    hs.color = "#94A3B8";
    return hs;
}

const char* component_color(std::size_t j) {
    // The mixture itself is drawn in palette color 1 (red).
    return palette_color(j == 0 ? 0 : j + 1);
}

std::vector<OutputPaneSpec> shared_univariate_panes() {
    std::vector<OutputPaneSpec> o = {
        {"model_comparison", "Model Comparisons", OutputKind::Table, true, {}},
        {"goodness_of_fit", "Chi-Squared Goodness-of-Fit Test", OutputKind::Table, true, {}},
        {"assignment_summary", "Component Assignments Summary", OutputKind::Table, true, {}},
        {"assignments", "Component Assignments by Row", OutputKind::Table, false, {}},
        {"density_trace", "Density Trace", OutputKind::Plot, false, {}},
        {"quantile_plot", "Quantile Plot", OutputKind::Plot, false, {}},
        {"qq_plot", "Quantile-Quantile Plot", OutputKind::Plot, false, {}}};
    append(o, distribution_panes());
    return o;
}

// Panes that the normal and the non-normal univariate mixtures have in common.
st::core::Result<bool> add_univariate_panes(ProcedureOutput& out, const st::model::DataBook& databook,
                                            const ProcedureRequest& request, const NumericColumnData& data,
                                            const std::vector<double>& sorted, const UniMixture& fit, const MixOptions& mo,
                                            const std::vector<MixFamily>& compare, st::core::JobContext& job) {
    const std::size_t n = sorted.size();
    const double nd = static_cast<double>(n);
    const int m = 3 * static_cast<int>(fit.size()) - 1;
    const auto settings = read_pane_settings(request, sorted.front(), sorted.back());
    if (!settings) return settings.error();
    const auto groups = read_groups(databook, request, data.row_indices);
    if (!groups) return groups.error();
    const auto crit = criteria(fit, m, nd);
    out.scalars["components"] = static_cast<double>(fit.size());
    out.scalars["clc"] = crit.clc;
    out.scalars["mean"] = fit.mixture_mean();
    out.scalars["std_dev"] = fit.mixture_sd();

    if (request.output_enabled("model_comparison")) {
        auto t = comparison_table();
        for (MixFamily f : compare) {
            for (int k = 1; k <= std::clamp(request.option_int("max_components", 4), 1, kMaxMixtureComponents); ++k) {
                const int params = 3 * k - 1;
                if (static_cast<std::size_t>(params) >= n) break;
                const auto r = f == fit.family && k == static_cast<int>(fit.size()) && fit.converged
                                   ? st::core::Result<UniMixture>(fit)
                                   : fit_uni_mixture(sorted, f, comparison_options(mo, k, n), job);
                if (!r) {
                    t.rows.push_back({family_label(f), static_cast<std::int64_t>(k), static_cast<std::int64_t>(params), std::monostate{},
                                      std::monostate{}, std::monostate{}, std::monostate{}, "could not be fitted"});
                    continue;
                }
                const auto c = criteria(*r, params, nd);
                t.rows.push_back({family_label(f), static_cast<std::int64_t>(k), static_cast<std::int64_t>(params), r->log_likelihood,
                                  c.aic, c.bic, c.clc, model_note(*r)});
            }
        }
        out.tables.push_back(std::move(t));
    }

    const NamedDist dist{std::string(family_label(fit.family)) + " mixture", fit.functions(), false};
    if (request.output_enabled("goodness_of_fit")) {
        const auto g = chi2_equiprobable(sorted, dist.f.quantile, m, 5.0);
        out.tables.push_back(chi2_table(g, "Chi-Squared Goodness-of-Fit Test - " + data.name));
        if (std::isfinite(g.p_value)) {
            out.scalars["chi2"] = g.statistic;
            out.scalars["chi2_df"] = static_cast<double>(g.df);
            out.scalars["chi2_pvalue"] = g.p_value;
        }
    }

    std::vector<std::size_t> component;
    for (double v : data.values) component.push_back(fit.classify(v));
    add_assignments(out, request, component, data.row_indices, data.total_rows, fit.size(), *groups, {data.name}, {&data.values});
    add_distribution_panes(out, request, *settings, {dist}, data.name);
    if (request.output_enabled("density_trace", false)) out.plots.push_back(density_trace_plot(sorted, request, data.name));
    if (request.output_enabled("quantile_plot", false)) out.plots.push_back(quantile_plot(sorted, {dist}, data.name));
    if (request.output_enabled("qq_plot", false)) {
        std::vector<double> p(n);
        for (std::size_t i = 0; i < n; ++i) p[i] = (static_cast<double>(i) + 0.5) / nd;
        out.plots.push_back(quantile_quantile_plot(sorted, p, dist, data.name));
    }
    return true;
}

std::vector<OptionSpec> univariate_options(std::vector<OptionSpec> own) {
    append(own, distribution_pane_options());
    append(own, density_trace_options());
    return own;
}

std::vector<SaveItemSpec> univariate_save_items() {
    std::vector<SaveItemSpec> s = {component_save_item()};
    append(s, distribution_save_items());
    return s;
}

// =============================================================================
//  16. MIXTURE_UNIV — Univariate Gaussian Mixture
// =============================================================================
class MixtureUnivProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MIXTURE_UNIV",
            "Univariate Mixture Distribution Fit",
            "Describe/Distribution Fitting/Univariate Mixture",
            "Describe",
            "Fits a mixture of 1 to 10 normal distributions via the EM algorithm with several starts, reporting component weights, means, SDs, log-likelihood, AIC, BIC, CLC, a goodness-of-fit test, component assignments, tail areas and critical values.",
            "Distribution Fitting (Univariate Mixture Distributions).md",
            {"mixture", "em", "bimodal", "gaussian"},
            {"GAUSSIANMIXTURE", "GMM1D"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric column", ""}, group_input()};
    }

    std::vector<OptionSpec> options() const override {
        return univariate_options(mixture_options(200, 2000.0, "Relative change of the log-likelihood at convergence; blank = 1e-8 (1e-9 for more than 2 components)"));
    }

    std::vector<OutputPaneSpec> outputs() const override {
        std::vector<OutputPaneSpec> o = {
            {"components", "Mixture Components", OutputKind::Table, true, {}},
            {"fit", "Model Fit Comparison", OutputKind::Table, true, {}},
            {"plot", "Histogram & Mixture Density Overlay", OutputKind::Plot, true, {}}};
        append(o, shared_univariate_panes());
        return o;
    }

    std::vector<SaveItemSpec> save_items() const override { return univariate_save_items(); }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto sorted = st::math::clean_and_sort(data_res->values);
        const std::size_t n = sorted.size();
        const MixOptions mo = read_mix_options(request, 200, 1e-8);
        const std::size_t need = static_cast<std::size_t>(std::max(6, 3 * mo.components));
        if (n < need) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "At least " + std::to_string(need) + " observations required for a " +
                                            std::to_string(mo.components) + "-component mixture");
        }
        if (auto err = require_variation(sorted, data_res->name)) return *err;
        const auto stats = st::math::compute_summary_stats(sorted);
        const double nd = static_cast<double>(n);

        const auto fit = fit_uni_mixture(sorted, MixFamily::Normal, mo, job);
        if (!fit) return fit.error();
        const std::size_t k = fit->size();
        const int m = 3 * static_cast<int>(k) - 1;
        const double ll = fit->log_likelihood;
        const auto crit = criteria(*fit, m, nd);

        // Single normal comparison
        double ll_single = 0.0;
        for (double v : sorted) ll_single += log_normal_pdf(v, stats.mean, stats.stddev * std::sqrt((nd - 1.0) / nd));
        const double bic_single = 2.0 * std::log(nd) - 2.0 * ll_single;

        const std::string name = std::to_string(k) + "-Component";
        ProcedureOutput out;
        out.procedure_id = "MIXTURE_UNIV";
        out.title = "Univariate " + name + " Gaussian Mixture - " + data_res->name;
        warn(out, mixture_warning(*fit, mo.max_iter));
        for (std::size_t j = 0; j < k; ++j) {
            const std::string id = std::to_string(j + 1);
            out.scalars["w" + id] = fit->weight[j];
            out.scalars["mu" + id] = fit->mean[j];
            out.scalars["sigma" + id] = fit->sd[j];
        }
        out.scalars["log_likelihood"] = ll;
        out.scalars["aic"] = crit.aic;
        out.scalars["bic"] = crit.bic;
        out.scalars["bic_single"] = bic_single;
        out.scalars["iterations"] = static_cast<double>(fit->iterations);

        if (request.output_enabled("components")) {
            TableOutput t;
            t.key = "components";
            t.title = "Estimated Mixture Components (EM, " + std::to_string(fit->iterations) + " iter)";
            t.headers = {"Component", "Weight (pi)", "Mean", "Std. Dev."};
            for (std::size_t j = 0; j < k; ++j) {
                t.rows.push_back({"Component " + std::to_string(j + 1), fit->weight[j], fit->mean[j], fit->sd[j]});
            }
            t.rows.push_back({"Combined", 1.0, fit->mixture_mean(), fit->mixture_sd()});
            t.footnotes.push_back(starts_note(*fit));
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("fit")) {
            TableOutput t;
            t.key = "fit";
            t.title = "Model Fit Comparison";
            t.headers = {"Model", "Params", "Log-Likelihood", "AIC", "BIC"};
            t.rows.push_back({"1-Component Normal", static_cast<std::int64_t>(2), ll_single, 4.0 - 2.0 * ll_single, bic_single});
            if (k > 1) t.rows.push_back({name + " Mixture", static_cast<std::int64_t>(m), ll, crit.aic, crit.bic});
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("plot")) {
            PlotSpec p;
            p.key = "plot";
            p.title = name + " Gaussian Mixture Overlay - " + data_res->name;
            p.kind = PlotKind::Histogram;
            p.x_label = data_res->name;
            p.y_label = "Density";
            p.series.push_back(density_histogram(sorted));
            std::vector<double> x(120), total(120, 0.0);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = sorted.front() + (sorted.back() - sorted.front()) * static_cast<double>(i) / 119.0;
            for (std::size_t j = 0; j < k; ++j) {
                std::vector<double> y;
                for (std::size_t i = 0; i < x.size(); ++i) {
                    y.push_back(fit->weight[j] * fit->component_pdf(j, x[i]));
                    total[i] += y.back();
                }
                p.series.push_back(curve("Component " + std::to_string(j + 1), x, std::move(y), component_color(j), "dash"));
            }
            p.series.push_back(curve("Mixture PDF", x, std::move(total), "#DC2626"));
            out.plots.push_back(std::move(p));
        }

        const auto done = add_univariate_panes(out, databook, request, *data_res, sorted, *fit, mo, {MixFamily::Normal}, job);
        if (!done) return done.error();

        for (std::size_t j = 0; j < k; ++j) {
            out.analysis_summary += (j ? " | " : "") + std::string("Component ") + std::to_string(j + 1) + ": w=" + fmt_num(fit->weight[j], 3) +
                                    ", mu=" + fmt_num(fit->mean[j], 4) + ", sd=" + fmt_num(fit->sd[j], 4);
        }
        out.analysis_summary += " (BIC=" + fmt_num(crit.bic) + ").";
        return out;
    }
};

// =============================================================================
//  17. MIXTURE_BIV — Bivariate Gaussian Mixture
// =============================================================================
class MixtureBivProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MIXTURE_BIV",
            "Bivariate Mixture Distribution Fit",
            "Describe/Distribution Fitting/Bivariate Mixture",
            "Describe",
            "Fits a mixture of 1 to 10 bivariate normal distributions on (X, Y) via the EM algorithm with several starts.",
            "Distribution Fitting (Bivariate Mixture Distributions).md",
            {"mixture", "bivariate", "em", "gmm"},
            {"GMM2D"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X variable", InputKind::NumericColumn, true, "First numeric variable", ""},
            {"Y", "Y variable", InputKind::NumericColumn, true, "Second numeric variable", ""},
            group_input()
        };
    }

    std::vector<OptionSpec> options() const override {
        auto o = mixture_options(200, 2000.0, "Relative change of the log-likelihood at convergence; blank = 1e-7 (1e-9 for more than 2 components)");
        o.push_back({"grid", "Resolution of the density and histogram plots", OptionKind::Int, 41, 5.0, 201.0, true, {},
                     "Number of grid points per axis of the density plots"});
        o.push_back({"classes", "Classes per axis of the frequency histogram", OptionKind::Int, 10, 2.0, 100.0, true, {}, ""});
        o.push_back({"density_width", "Nonparametric density interval width (%)", OptionKind::Double, 30.0, 1.0, 100.0, true, {},
                     "Width of the moving window per axis, in percent of the range of the data"});
        return o;
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"components", "Bivariate Components", OutputKind::Table, true, {}},
            {"plot", "Clustered Scatterplot", OutputKind::Plot, true, {}},
            {"model_comparison", "Model Comparisons", OutputKind::Table, true, {}},
            {"assignment_summary", "Component Assignments Summary", OutputKind::Table, true, {}},
            {"assignments", "Component Assignments by Row", OutputKind::Table, false, {}},
            {"density_plot", "Fitted Density (contour)", OutputKind::Plot, false, {}},
            {"surface_plot", "Fitted Density (surface)", OutputKind::Plot, false, {}},
            {"histogram_plot", "Bivariate Frequency Histogram", OutputKind::Plot, false, {}},
            {"nonparametric_plot", "Nonparametric Density Estimate", OutputKind::Plot, false, {}}
        };
    }

    std::vector<SaveItemSpec> save_items() const override { return {component_save_item()}; }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto md_res = extract_multi_numeric(databook, request, {request.input_str("X"), request.input_str("Y")});
        if (!md_res) return md_res.error();
        const auto& md = *md_res;
        const auto& x = md.cols[0];
        const auto& y = md.cols[1];
        const std::size_t n = md.row_indices.size();
        const MixOptions mo = read_mix_options(request, 200, 1e-7);
        const std::size_t need = static_cast<std::size_t>(std::max(8, 6 * mo.components - 4));
        if (n < need) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "At least " + std::to_string(need) + " complete pairs required");
        }
        const double nd = static_cast<double>(n);
        for (std::size_t j = 0; j < 2; ++j) {
            if (auto err = require_variation(md.cols[j], md.names[j])) return *err;
        }
        const auto groups = read_groups(databook, request, md.row_indices);
        if (!groups) return groups.error();

        const auto fit = fit_biv_mixture(x, y, mo, job);
        if (!fit) return fit.error();
        const std::size_t k = fit->comp.size();
        const double ll = fit->log_likelihood;
        const auto crit = criteria(*fit, 6 * static_cast<int>(k) - 1, nd);

        ProcedureOutput out;
        out.procedure_id = "MIXTURE_BIV";
        out.title = "Bivariate " + std::to_string(k) + "-Component Gaussian Mixture";
        warn(out, mixture_warning(*fit, mo.max_iter));
        out.scalars["components"] = static_cast<double>(k);
        out.scalars["log_likelihood"] = ll;
        out.scalars["aic"] = crit.aic;
        out.scalars["bic"] = crit.bic;
        out.scalars["clc"] = crit.clc;
        out.scalars["iterations"] = static_cast<double>(fit->iterations);

        TableOutput ct;
        ct.key = "components";
        ct.title = "Estimated Bivariate Components (EM, " + std::to_string(fit->iterations) + " iter)";
        ct.headers = {"Component", "Weight", "Mean X", "Mean Y", "SD X", "SD Y", "Corr(X,Y)"};
        const auto add_row = [&](const std::string& label, double w, const Eigen::Vector2d& mean, const Eigen::Matrix2d& cov) {
            const double s1 = std::sqrt(cov(0, 0)), s2 = std::sqrt(cov(1, 1));
            ct.rows.push_back({label, w, mean(0), mean(1), s1, s2, cov(0, 1) / (s1 * s2)});
        };
        Eigen::Vector2d mean = Eigen::Vector2d::Zero();
        for (std::size_t j = 0; j < k; ++j) {
            out.scalars["w" + std::to_string(j + 1)] = fit->comp[j].weight;
            add_row("Component " + std::to_string(j + 1), fit->comp[j].weight, fit->comp[j].mean, fit->comp[j].cov);
            mean += fit->comp[j].weight * fit->comp[j].mean;
        }
        Eigen::Matrix2d cov = Eigen::Matrix2d::Zero();
        for (const auto& c : fit->comp) {
            const Eigen::Vector2d d = c.mean - mean;
            cov += c.weight * (c.cov + d * d.transpose());
        }
        add_row("Combined", 1.0, mean, cov);
        ct.footnotes.push_back("Log-likelihood = " + fmt_num(ll) + ", BIC = " + fmt_num(crit.bic));
        ct.footnotes.push_back(starts_note(*fit));
        if (md.dropped_rows > 0) ct.footnotes.push_back("Rows omitted because of missing values: " + std::to_string(md.dropped_rows));
        if (request.output_enabled("components")) out.tables.push_back(std::move(ct));

        if (request.output_enabled("model_comparison")) {
            auto t = comparison_table();
            for (int q = 1; q <= std::clamp(request.option_int("max_components", 4), 1, kMaxMixtureComponents); ++q) {
                const int params = 6 * q - 1;
                if (static_cast<std::size_t>(params) >= n) break;
                const auto r = q == static_cast<int>(k) && fit->converged ? st::core::Result<BivMixture>(*fit)
                                                                          : fit_biv_mixture(x, y, comparison_options(mo, q, n), job);
                if (!r) continue;
                const auto c = criteria(*r, params, nd);
                t.rows.push_back({"Bivariate normal", static_cast<std::int64_t>(q), static_cast<std::int64_t>(params), r->log_likelihood,
                                  c.aic, c.bic, c.clc, model_note(*r)});
            }
            out.tables.push_back(std::move(t));
        }

        std::vector<std::size_t> component(n);
        for (std::size_t i = 0; i < n; ++i) component[i] = fit->classify(x[i], y[i]);
        add_assignments(out, request, component, md.row_indices, md.total_rows, k, *groups, md.names, {&x, &y});

        if (request.output_enabled("plot")) {
            PlotSpec p;
            p.key = "plot";
            p.title = "Bivariate Mixture Assignment: " + md.names[0] + " vs " + md.names[1];
            p.kind = PlotKind::Scatter;
            p.x_label = md.names[0];
            p.y_label = md.names[1];
            for (std::size_t j = 0; j < k; ++j) {
                PlotSeries s;
                s.name = "Component " + std::to_string(j + 1);
                s.kind = PlotKind::Scatter;
                s.color = palette_color(j);
                for (std::size_t i = 0; i < n; ++i) {
                    if (component[i] != j) continue;
                    s.x.push_back(x[i]);
                    s.y.push_back(y[i]);
                }
                p.series.push_back(std::move(s));
            }
            out.plots.push_back(std::move(p));
        }

        const auto [x0, x1] = std::minmax_element(x.begin(), x.end());
        const auto [y0, y1] = std::minmax_element(y.begin(), y.end());
        const double rx = *x1 - *x0, ry = *y1 - *y0;
        // Value of f at the centers of a grid of g x g cells over the range of the data.
        const auto grid_plot = [&](const char* key, const std::string& title, PlotKind kind, int g, bool cells, const auto& f) {
            PlotSpec p;
            p.key = key;
            p.title = title + ": " + md.names[0] + " and " + md.names[1];
            p.kind = kind;
            p.x_label = md.names[0];
            p.y_label = md.names[1];
            const auto at = [&](double lo, double range, int i) {
                return lo + range * (cells ? (i + 0.5) / g : static_cast<double>(i) / (g - 1));
            };
            for (int i = 0; i < g; ++i) p.col_labels.push_back(fmt_num(at(*x0, rx, i), 4));
            for (int i = 0; i < g; ++i) {
                p.row_labels.push_back(fmt_num(at(*y0, ry, i), 4));
                std::vector<double> r(static_cast<std::size_t>(g));
                for (int j = 0; j < g; ++j) r[static_cast<std::size_t>(j)] = f(at(*x0, rx, j), at(*y0, ry, i));
                p.matrix.push_back(std::move(r));
                job.throw_if_cancelled();
            }
            out.plots.push_back(std::move(p));
        };
        const int grid = std::clamp(request.option_int("grid", 41), 5, 201);
        const auto density = [&](double a, double b) { return fit->pdf(a, b); };
        if (request.output_enabled("density_plot", false)) grid_plot("density_plot", "Fitted Density", PlotKind::Contour, grid, false, density);
        if (request.output_enabled("surface_plot", false)) grid_plot("surface_plot", "Fitted Density", PlotKind::Surface3D, grid, false, density);
        if (request.output_enabled("histogram_plot", false)) {
            const int g = std::clamp(request.option_int("classes", 10), 2, 100);
            std::vector<double> count(static_cast<std::size_t>(g * g), 0.0);
            const auto cell = [g](double v, double lo, double range) { return std::clamp(static_cast<int>((v - lo) / range * g), 0, g - 1); };
            for (std::size_t i = 0; i < n; ++i) count[static_cast<std::size_t>(cell(y[i], *y0, ry) * g + cell(x[i], *x0, rx))] += 1.0;
            grid_plot("histogram_plot", "Frequency Histogram", PlotKind::Heatmap, g, true, [&](double a, double b) {
                return count[static_cast<std::size_t>(cell(b, *y0, ry) * g + cell(a, *x0, rx))];
            });
        }
        if (request.output_enabled("nonparametric_plot", false)) {
            // Product of the cosine weights of the density trace along each axis.
            const double w = std::clamp(request.option_double("density_width", 30.0), 1.0, 100.0) / 100.0;
            const double hx = w * rx, hy = w * ry;
            const auto weight = [](double u) { return std::abs(u) < 0.5 ? 1.0 + std::cos(2.0 * kPi * u) : 0.0; };
            grid_plot("nonparametric_plot", "Nonparametric Density Estimate", PlotKind::Contour, std::min(grid, n > 20000 ? 41 : 201), false,
                      [&](double a, double b) {
                          double s = 0.0;
                          for (std::size_t i = 0; i < n; ++i) {
                              const double u = weight((a - x[i]) / hx);
                              if (u > 0.0) s += u * weight((b - y[i]) / hy);
                          }
                          return s / (nd * hx * hy);
                      });
        }

        out.analysis_summary = "Fitted " + std::to_string(k) + "-component bivariate Gaussian mixture (LL = " + fmt_num(ll) +
                               ", BIC = " + fmt_num(crit.bic) + ").";
        return out;
    }
};

// =============================================================================
//  18. MIXTURE_NONNORM — Lognormal, Weibull, Gamma or Normal Mixture
// =============================================================================
class MixtureNonNormProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MIXTURE_NONNORM",
            "Non-Normal Mixture Distribution Fit",
            "Describe/Distribution Fitting/Non-Normal Mixture",
            "Describe",
            "Fits a mixture of 1 to 10 Lognormal, Weibull, Gamma or Normal distributions via the EM algorithm with several starts and compares the four families.",
            "Distribution Fitting (Non-Normal Mixture Distributions).md",
            {"mixture", "lognormal", "weibull", "gamma", "em"},
            {"NONNORMMIXTURE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric column; strictly positive unless the components are Normal", ""},
                group_input()};
    }

    std::vector<OptionSpec> options() const override {
        std::vector<OptionSpec> o = {
            {"distribution", "Component distribution", OptionKind::Enum, "Lognormal", 0.0, 0.0, false,
             {"Lognormal", "Weibull", "Gamma", "Normal"}, "Component family"},
            {"all_distributions", "Compare all distributions", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Model Comparisons table: all four families instead of the chosen one only"}};
        auto shared = mixture_options(100, 500.0, "Relative change of the log-likelihood at convergence; blank = 1e-6 (Lognormal and Normal 1e-8; more than 2 components 1e-9)");
        for (auto& s : shared) {
            if (s.key == "max_components") s.default_value = 3;
        }
        append(o, std::move(shared));
        return univariate_options(std::move(o));
    }

    std::vector<OutputPaneSpec> outputs() const override {
        std::vector<OutputPaneSpec> o = {
            {"components", "Mixture Components", OutputKind::Table, true, {}},
            {"plot", "Histogram & Mixture Overlay", OutputKind::Plot, true, {}}};
        append(o, shared_univariate_panes());
        return o;
    }

    std::vector<SaveItemSpec> save_items() const override { return univariate_save_items(); }

    st::core::Result<ProcedureOutput> run(const st::model::DataBook& databook,
                                          const ProcedureRequest& request,
                                          st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const std::vector<MixFamily> families = {MixFamily::Normal, MixFamily::Weibull, MixFamily::Gamma, MixFamily::Lognormal};
        const std::string wanted = to_lower_ascii(request.option_str("distribution", "Lognormal"));
        const auto chosen = std::find_if(families.begin(), families.end(), [&](MixFamily f) { return to_lower_ascii(family_label(f)) == wanted; });
        if (chosen == families.end()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "distribution must be Lognormal, Weibull, Gamma or Normal");
        }
        const MixFamily family = *chosen;
        const bool logs = family == MixFamily::Normal || family == MixFamily::Lognormal;
        const MixOptions mo = read_mix_options(request, 100, logs ? 1e-8 : 1e-6);

        const auto data_res = extract_numeric_column(databook, request, request.input_str("Data"));
        if (!data_res) return data_res.error();
        const auto sorted = st::math::clean_and_sort(data_res->values);
        const std::size_t n = sorted.size();
        const std::size_t need = static_cast<std::size_t>(std::max(6, 3 * mo.components));
        const bool positive = n > 0 && sorted.front() > 0.0;
        if (n < need || (!positive && family != MixFamily::Normal)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Non-normal mixture requires at least " + std::to_string(need) + " strictly positive observations");
        }
        const double nd = static_cast<double>(n);
        if (auto err = require_variation(sorted, data_res->name)) return *err;

        const auto fit = fit_uni_mixture(sorted, family, mo, job);
        if (!fit) return fit.error();
        const std::size_t k = fit->size();
        const double ll = fit->log_likelihood;
        const auto crit = criteria(*fit, 3 * static_cast<int>(k) - 1, nd);
        const std::string label = family_label(family);

        ProcedureOutput out;
        out.procedure_id = "MIXTURE_NONNORM";
        out.title = "Non-Normal " + std::to_string(k) + "-Component " + label + " Mixture - " + data_res->name;
        warn(out, mixture_warning(*fit, mo.max_iter));
        for (std::size_t j = 0; j < k; ++j) {
            const std::string id = std::to_string(j + 1);
            out.scalars["w" + id] = fit->weight[j];
            out.scalars["mean" + id] = fit->mean[j];
            out.scalars["sd" + id] = fit->sd[j];
            out.scalars[family_param(family, 0) + id] = fit->param[j][0];
            out.scalars[family_param(family, 1) + id] = fit->param[j][1];
        }
        out.scalars["log_likelihood"] = ll;
        out.scalars["aic"] = crit.aic;
        out.scalars["bic"] = crit.bic;
        out.scalars["iterations"] = static_cast<double>(fit->iterations);

        if (request.output_enabled("components")) {
            TableOutput t;
            t.key = "components";
            t.title = label + " Mixture Components";
            t.headers = {"Component", "Weight", family_param(family, 0), family_param(family, 1), "Mean", "Std. Dev."};
            for (std::size_t j = 0; j < k; ++j) {
                t.rows.push_back({"Component " + std::to_string(j + 1), fit->weight[j], fit->param[j][0], fit->param[j][1], num_cell(fit->mean[j]),
                                  num_cell(fit->sd[j])});
            }
            t.rows.push_back({"Combined", 1.0, std::monostate{}, std::monostate{}, num_cell(fit->mixture_mean()), num_cell(fit->mixture_sd())});
            t.footnotes.push_back("Log-likelihood = " + fmt_num(ll) + ", BIC = " + fmt_num(crit.bic));
            t.footnotes.push_back(starts_note(*fit));
            out.tables.push_back(std::move(t));
        }

        if (request.output_enabled("plot")) {
            PlotSpec p;
            p.key = "plot";
            p.title = label + " Mixture Overlay - " + data_res->name;
            p.kind = PlotKind::Histogram;
            p.x_label = data_res->name;
            p.y_label = "Density";
            p.series.push_back(density_histogram(sorted));
            std::vector<double> x(120), total(120, 0.0);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = sorted.front() + (sorted.back() - sorted.front()) * static_cast<double>(i) / 119.0;
            std::vector<PlotSeries> parts;
            for (std::size_t j = 0; j < k; ++j) {
                std::vector<double> y;
                for (std::size_t i = 0; i < x.size(); ++i) {
                    y.push_back(fit->weight[j] * fit->component_pdf(j, x[i]));
                    total[i] += y.back();
                }
                parts.push_back(curve("Component " + std::to_string(j + 1), x, std::move(y), component_color(j), "dash"));
            }
            p.series.push_back(curve(label + " Mixture", x, std::move(total), "#DC2626"));
            append(p.series, std::move(parts));
            out.plots.push_back(std::move(p));
        }

        std::vector<MixFamily> compare = {family};
        if (request.option_bool("all_distributions", true)) compare = positive ? families : std::vector<MixFamily>{MixFamily::Normal};
        const auto done = add_univariate_panes(out, databook, request, *data_res, sorted, *fit, mo, compare, job);
        if (!done) return done.error();

        out.analysis_summary = "Fitted " + std::to_string(k) + "-component " + label + " mixture (LL = " + fmt_num(ll) +
                               ", BIC = " + fmt_num(crit.bic) + ").";
        return out;
    }
};

}  // namespace

void register_mixture_describe_procedures(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<MixtureUnivProcedure>());
    registry.register_procedure(std::make_shared<MixtureBivProcedure>());
    registry.register_procedure(std::make_shared<MixtureNonNormProcedure>());
}

}  // namespace st::proc
