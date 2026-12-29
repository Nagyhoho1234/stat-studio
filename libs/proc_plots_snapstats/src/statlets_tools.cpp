#include "plots_helpers.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/goodness_of_fit.hpp"
#include "st/math/kriging.hpp"
#include "st/math/linalg.hpp"
#include "st/math/nonparametric.hpp"
#include "st/math/timeseries.hpp"

#include <optional>
#include <functional>
#include <boost/math/distributions/non_central_f.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace st::proc {
namespace {

using namespace st::engine;
using namespace st::proc::ps;

// ============================================================================
// 1. STATLETBIVARIATE — Bivariate Density Statlet
// ============================================================================
class StatletBivariateProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETBIVARIATE", "Bivariate Density Statlet", "Statlets/Two-Variable/Bivariate Density", "Statlets",
                         "2D Gaussian kernel density estimate producing contour and surface grids.",
                         {"statlet", "bivariate", "kde", "density"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, true, "X variable", {}},
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Y variable", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"grid_size", "Grid Size", OptionKind::Int, 24, 8, 60, true, {}, "Grid points per axis"},
            {"bw_scale", "Bandwidth Scale", OptionKind::Double, 1.0, 0.2, 5.0, true, {}, "KDE bandwidth multiplier"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Density Summary", OutputKind::Table, true, {}},
            {"contour", "Bivariate Density Contour", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y", "Data"})});
        if (!mn) return mn.error();
        if (mn->row_indices.size() < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=3 (X,Y) pairs.");
        if (is_constant(mn->cols[0]) || is_constant(mn->cols[1])) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "X and Y must both vary; a density cannot be estimated.");
        }
        const auto g_r = bounded_int(req, "grid_size", 24, 8, 60);
        if (!g_r) return g_r.error();
        const auto g = static_cast<std::size_t>(*g_r);
        const double bw = req.option_double("bw_scale", 1.0);
        if (!(bw > 0.0)) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Bandwidth scale must be positive.");
        const auto kde = compute_bivariate_kde(mn->cols[0], mn->cols[1], g, g, bw, &job);
        job.throw_if_cancelled();
        double dmax = 0.0;
        for (const auto& row : kde.density) for (double v : row) dmax = std::max(dmax, v);
        const double r = pearson_or_nan(mn->cols[0], mn->cols[1]);

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Bivariate KDE Parameters";
        tbl.headers = {"Parameter", "Value"};
        tbl.rows = {
            {"Pairs (n)", static_cast<std::int64_t>(mn->row_indices.size())},
            {"Bandwidth X (hx)", kde.hx}, {"Bandwidth Y (hy)", kde.hy},
            {"Peak Density", dmax}, {"Pearson r", r}
        };

        PlotSpec p;
        p.key = "contour";
        p.title = "Bivariate Density: " + mn->names[1] + " vs " + mn->names[0];
        p.kind = PlotKind::Contour;
        p.x_label = mn->names[0];
        p.y_label = mn->names[1];
        p.matrix = kde.density;
        for (double v : kde.gx) p.col_labels.push_back(fmt_num(v, 4));
        for (double v : kde.gy) p.row_labels.push_back(fmt_num(v, 4));

        ProcedureOutput out;
        out.procedure_id = "STATLETBIVARIATE";
        note_dropped(out, mn->dropped_rows);
        out.title = p.title;
        out.scalars["peak_density"] = dmax;
        out.scalars["r"] = r;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Bivariate Gaussian KDE on " + std::to_string(g) + "x" + std::to_string(g) + " grid (r = " + fmt_num(r, 4) + ").";
        return out;
    }
};

// ============================================================================
// 2. STATLETCAPABILITY — Process Capability Analysis Statlet
// ============================================================================
class StatletCapabilityProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETCAPABILITY", "Process Capability Analysis Statlet", "Statlets/Quality/Process Capability", "Statlets",
                         "Capability summary with Cp, Cpk, Pp, Ppk, Cpm, and PPM defect estimates.",
                         {"statlet", "capability", "cpk"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Measurements", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return spec_limit_options();
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"indices", "Capability Indices", OutputKind::Table, true, {}},
            {"plot", "Capability Histogram", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        if (col->values.size() < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=3 observations.");
        const auto lim = read_spec_limits(req);
        if (!lim) return lim.error();
        const auto m = compute_capability(col->values, lim->has_lsl, lim->lsl, lim->has_usl, lim->usl,
                                          lim->has_target, lim->target, lim->subgroup_size, col->row_indices);

        TableOutput tbl;
        tbl.key = "indices";
        tbl.title = "Capability Summary";
        tbl.headers = {"Index", "Value"};
        tbl.rows = {
            {"Cp", m.cp}, {"Cpk", m.cpk}, {"Pp", m.pp}, {"Ppk", m.ppk},
            {"Cpm", m.cpm}, {"Total PPM", m.ppm_total}, {"Z bench", m.z_bench}
        };

        const auto h = st::math::compute_histogram(col->values, 0);
        PlotSpec p;
        p.key = "plot";
        p.title = "Capability Statlet: " + col->name;
        p.kind = PlotKind::Histogram;
        PlotSeries s;
        s.name = col->name;
        s.kind = PlotKind::Histogram;
        s.x = h.midpoints;
        for (std::size_t c : h.counts) s.y.push_back(static_cast<double>(c));
        p.series.push_back(std::move(s));
        if (lim->has_lsl) p.ref_lines.push_back({false, lim->lsl, "LSL", "#DC2626", "dash"});
        if (lim->has_usl) p.ref_lines.push_back({false, lim->usl, "USL", "#DC2626", "dash"});

        ProcedureOutput out;
        out.procedure_id = "STATLETCAPABILITY";
        out.title = p.title;
        out.scalars["cp"] = m.cp;
        out.scalars["cpk"] = m.cpk;
        out.scalars["ppk"] = m.ppk;
        out.scalars["ppm_total"] = m.ppm_total;
        out.alert_status = std::isnan(m.cpk) ? "warning" : (m.cpk < 1.0 ? "alert" : (m.cpk < 1.33 ? "warning" : "ok"));
        note_dropped(out, col->missing_count);
        if (std::isnan(m.cpk)) out.warnings.push_back("Short-term variation cannot be estimated from these data; Cpk is not computable.");
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Capability statlet: Cp=" + fmt_num(m.cp, 3) + ", Cpk=" + fmt_num(m.cpk, 3) + ", PPM=" + fmt_num(m.ppm_total, 4) + ".";
        return out;
    }
};

// ============================================================================
// 3. STATLETCONTROL — Capability Control Chart Design Statlet
// ============================================================================
class StatletControlProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETCONTROL", "Capability Control Chart Design Statlet", "Statlets/Quality/Control Chart Design", "Statlets",
                         "Sample size, control limits and OC/ARL curves for control charts of Cp, Pp, Cpk, Ppk, proportions and rates.",
                         {"statlet", "control-chart", "arl", "spc"});
    }
    std::vector<InputFieldSpec> inputs() const override { return {}; }
    std::vector<OptionSpec> options() const override {
        return {
            {"parameter", "Parameter", OptionKind::Enum, "Cpk", 0, 0, false,
             {"Cp", "Pp", "Cpk", "Ppk", "proportion", "rate"}, "Statistic plotted on the chart"},
            {"centerline", "Centerline", OptionKind::Double, 1.5, 0.0, 1e9, true, {}, "Value of the parameter when the process behaves normally"},
            {"alternative", "Alternative Value", OptionKind::Double, 1.0, 0.0, 1e9, true, {}, "Value that must be detected"},
            {"alpha", "Alpha Risk", OptionKind::Double, 0.001, 1e-9, 0.5, true, {}, "Total false alarm probability per sample"},
            {"sides", "Chart Type", OptionKind::Enum, "one", 0, 0, false, {"one", "two"},
             "one: a single limit on the side of the alternative; two: upper and lower limits"},
            {"basis", "Base Sample Size On", OptionKind::Enum, "power", 0, 0, false, {"power", "arl"}, "Goal at the alternative value"},
            {"power", "Power", OptionKind::Double, 0.90, 0.01, 0.9999, true, {}, "Probability of an alert at the alternative"},
            {"arl", "Average Run Length", OptionKind::Double, 2.0, 1.0001, 1e6, true, {}, "Average samples until an alert at the alternative"},
            {"max_n", "Maximum n", OptionKind::Int, 5000, 3, 100000, true, {}, "Largest sample size considered"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"design", "Control Chart Design", OutputKind::Table, true, {}},
            {"oc", "OC Curve", OutputKind::Plot, true, {}},
            {"arl", "ARL Curve", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook&,
                                          const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        const std::string raw = req.option_str("parameter", "Cpk");
        const std::string key = to_lower_ascii(raw);
        Design d;
        if (key == "cp" || key == "pp") d.kind = Kind::Chi2;
        else if (key == "cpk" || key == "ppk") d.kind = Kind::Normal;
        else if (key == "proportion") d.kind = Kind::Binomial;
        else if (key == "rate") d.kind = Kind::Poisson;
        else return bad("Unknown parameter: " + raw);
        d.c0 = req.option_double("centerline", 1.5);
        const double c1 = req.option_double("alternative", 1.0);
        const double alpha = req.option_double("alpha", 0.001);
        const std::string sides = to_lower_ascii(req.option_str("sides", "one"));
        const std::string basis = to_lower_ascii(req.option_str("basis", "power"));
        if (sides != "one" && sides != "two") return bad("'sides' must be one or two.");
        if (basis != "power" && basis != "arl") return bad("'basis' must be power or arl.");
        if (!(alpha > 0.0 && alpha <= 0.5)) return bad("Alpha must be between 0 and 0.5.");
        if (!(d.c0 > 0.0) || !(c1 > 0.0) || !std::isfinite(d.c0) || !std::isfinite(c1) || d.c0 == c1) {
            return bad("Centerline and alternative must be positive and different.");
        }
        if (d.kind == Kind::Binomial && (d.c0 >= 1.0 || c1 >= 1.0)) return bad("Proportions must be below 1.");
        double goal = req.option_double("power", 0.90);
        if (basis == "arl") {
            const double arl = req.option_double("arl", 2.0);
            if (!(arl > 1.0)) return bad("The average run length must be greater than 1.");
            goal = 1.0 / arl;
        }
        if (!(goal > 0.0 && goal < 1.0)) return bad("Power must be between 0 and 1.");
        const auto max_n = bounded_int(req, "max_n", 5000, 3, 100000);
        if (!max_n) return max_n.error();
        d.lower = sides == "two" || c1 < d.c0;
        d.upper = sides == "two" || c1 > d.c0;
        d.tail = sides == "two" ? 0.5 * alpha : alpha;

        bool found = false;
        for (d.n = 3; d.n <= *max_n; ++d.n) {
            if (d.n % 64 == 0) job.throw_if_cancelled();
            set_limits(d);
            if (alert_probability(d, c1) >= goal) {
                found = true;
                break;
            }
        }
        if (!found) {
            return st::core::make_error(st::core::ErrorCode::ConvergenceFailed,
                                        "No sample size up to " + std::to_string(*max_n) + " meets the goal.");
        }

        const double power = alert_probability(d, c1);
        const double false_alarm = alert_probability(d, d.c0);
        const std::string label = d.kind == Kind::Binomial ? "Proportion" : (d.kind == Kind::Poisson ? "Rate" : raw);
        TableOutput tbl;
        tbl.key = "design";
        tbl.title = "Capability Control Chart Design";
        tbl.headers = {"Parameter", "Value"};
        tbl.rows = {
            {"Charted parameter", label}, {"Required sample size (n)", static_cast<std::int64_t>(d.n)},
            {"Centerline", d.c0}, {"LCL", d.lower ? d.lcl : kNaN}, {"UCL", d.upper ? d.ucl : kNaN},
            {"False alarm probability", false_alarm},
            {"ARL at centerline", false_alarm > 0.0 ? 1.0 / false_alarm : std::numeric_limits<double>::infinity()},
            {"Alternative value", c1}, {"Power at alternative", power}, {"ARL at alternative", 1.0 / power}
        };
        if (d.kind == Kind::Normal || d.kind == Kind::Chi2) {
            tbl.footnotes.push_back("Sigma is taken to have n - 1 degrees of freedom" +
                                    std::string(d.kind == Kind::Normal ? "; limits use the normal approximation for the index." : "."));
        }

        auto curve = [&](const char* id, const std::string& title, const char* ylab, bool arl) {
            PlotSpec p;
            p.key = id;
            p.title = title;
            p.kind = PlotKind::Line;
            p.x_label = "True " + label;
            p.y_label = ylab;
            PlotSeries s;
            s.name = ylab;
            s.kind = PlotKind::Line;
            s.show_line = true;
            s.show_markers = false;
            const double lo = 0.5 * std::min(d.c0, c1);
            double hi = 1.5 * std::max(d.c0, c1);
            if (d.kind == Kind::Binomial) hi = std::min(hi, 0.999);
            for (int i = 0; i <= 100; ++i) {
                const double c = lo + (hi - lo) * i / 100.0;
                const double pa = alert_probability(d, c);
                if (arl && pa < 1e-6) continue;  // off any useful scale
                s.x.push_back(c);
                s.y.push_back(arl ? 1.0 / pa : 1.0 - pa);
            }
            p.series.push_back(std::move(s));
            if (d.lower) p.ref_lines.push_back({false, d.lcl, "LCL", "#DC2626", "dash"});
            if (d.upper) p.ref_lines.push_back({false, d.ucl, "UCL", "#DC2626", "dash"});
            return p;
        };

        ProcedureOutput out;
        out.procedure_id = "STATLETCONTROL";
        out.title = "Capability Control Chart Design";
        out.scalars["n"] = static_cast<double>(d.n);
        if (d.lower) out.scalars["lcl"] = d.lcl;
        if (d.upper) out.scalars["ucl"] = d.ucl;
        out.scalars["false_alarm"] = false_alarm;
        out.scalars["power"] = power;
        out.scalars["arl1"] = 1.0 / power;
        if (d.lower && d.lcl <= 0.0) out.warnings.push_back("The lower limit is 0, so the chart cannot signal a decrease.");
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(curve("oc", "OC Curve - n=" + std::to_string(d.n), "Pr(accept)", false));
        out.plots.push_back(curve("arl", "ARL Curve - n=" + std::to_string(d.n), "ARL", true));
        out.analysis_summary = "A sample of n=" + std::to_string(d.n) + " gives a " + fmt_num(100.0 * power, 4) +
                               "% chance of an alert when " + label + " = " + fmt_num(c1) + " (centerline " + fmt_num(d.c0) + ").";
        return out;
    }

private:
    enum class Kind { Chi2, Normal, Binomial, Poisson };
    struct Design {
        Kind kind{Kind::Normal};
        int n{3};
        double c0{0.0}, tail{0.0};
        bool lower{false}, upper{false};
        double lcl{0.0}, ucl{0.0};
        double x_lo{0.0}, x_hi{0.0};  // attribute charts: limits as counts, kept between sample sizes
    };

    static st::core::Error bad(const std::string& msg) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, msg);
    }
    static double count_cdf(const Design& d, double x, double c) {
        if (x < 0.0) return 0.0;
        if (d.kind == Kind::Binomial) return x >= d.n ? 1.0 : st::math::binomial_cdf(x, d.n, c);
        return st::math::poisson_cdf(x, c * d.n);
    }
    // Relative standard error of an estimated Cpk or Ppk.
    static double rel_se(const Design& d, double index) {
        return std::sqrt(1.0 / (9.0 * d.n * index * index) + 1.0 / (2.0 * (d.n - 1.0)));
    }
    static void set_limits(Design& d) {
        const double nu = d.n - 1.0;
        if (d.kind == Kind::Chi2) {
            d.lcl = d.c0 * std::sqrt(nu / st::math::chi2_quantile(1.0 - d.tail, nu));
            d.ucl = d.c0 * std::sqrt(nu / st::math::chi2_quantile(d.tail, nu));
        } else if (d.kind == Kind::Normal) {
            // A limit L is the sample index whose confidence bound equals the centerline:
            // L (1 +/- z se(L)) = c0. This reproduces the published limits (2.0, n = 40: 1.47471 and 3.04702).
            const double z = -st::math::normal_quantile(d.tail);
            auto solve = [&](double sign, double lo, double hi) {
                for (int i = 0; i < 100; ++i) {
                    const double mid = 0.5 * (lo + hi);
                    (mid * (1.0 + sign * z * rel_se(d, mid)) < d.c0 ? lo : hi) = mid;
                }
                return 0.5 * (lo + hi);
            };
            d.lcl = z / (3.0 * std::sqrt(static_cast<double>(d.n))) >= d.c0 ? 0.0 : solve(1.0, 0.0, d.c0);
            d.ucl = z >= std::sqrt(2.0 * nu) ? std::numeric_limits<double>::infinity() : solve(-1.0, d.c0, 1e6 * d.c0);
        } else {
            while (count_cdf(d, d.x_hi, d.c0) < 1.0 - d.tail) d.x_hi += 1.0;
            while (count_cdf(d, d.x_lo, d.c0) <= d.tail) d.x_lo += 1.0;
            d.lcl = d.x_lo / d.n;
            d.ucl = d.x_hi / d.n;
        }
    }
    static double alert_probability(const Design& d, double c) {
        const double nu = d.n - 1.0;
        double p = 0.0;
        if (d.kind == Kind::Chi2) {
            if (d.lower) p += st::math::chi2_sf(nu * c * c / (d.lcl * d.lcl), nu);
            if (d.upper) p += st::math::chi2_cdf(nu * c * c / (d.ucl * d.ucl), nu);
        } else if (d.kind == Kind::Normal) {
            if (d.lower && d.lcl > 0.0) p += st::math::normal_cdf((d.lcl - c) / (d.lcl * rel_se(d, d.lcl)));
            if (d.upper && std::isfinite(d.ucl)) p += st::math::normal_cdf((c - d.ucl) / (d.ucl * rel_se(d, d.ucl)));
        } else {
            if (d.lower) p += count_cdf(d, d.x_lo - 1.0, c);
            if (d.upper) p += 1.0 - count_cdf(d, d.x_hi, c);
        }
        return std::clamp(p, 0.0, 1.0);
    }
};

// ============================================================================
// 4. STATLETFRACTAL — Probabilistic Fractal (Chaos Game / Sierpinski / Barnsley)
// ============================================================================
class StatletFractalProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETFRACTAL", "Probabilistic Fractal (Statlet)", "Statlets/Simulation/Probabilistic Fractal", "Statlets",
                         "Iterated function system (IFS) generator for the Sierpinski triangle and the Barnsley fern.",
                         {"statlet", "fractal", "ifs", "chaos"});
    }
    std::vector<InputFieldSpec> inputs() const override { return {}; }
    std::vector<OptionSpec> options() const override {
        return {
            {"type", "Fractal Type", OptionKind::Enum, "sierpinski", 0, 0, false, {"sierpinski", "fern"}, "IFS preset"},
            {"points", "Iterations", OptionKind::Int, 2000, 100, 20000, true, {}, "Number of generated points"},
            {"seed", "Random Seed", OptionKind::Int, 42, 0, 1000000, true, {}, "Deterministic PRNG seed"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "IFS Parameters", OutputKind::Table, true, {}},
            {"plot", "Fractal Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook&,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const std::string kind = to_lower_ascii(req.option_str("type", "sierpinski"));
        if (kind != "sierpinski" && kind != "fern") {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Unknown fractal type: " + kind);
        }
        const auto n_r = bounded_int(req, "points", 2000, 100, 20000);
        if (!n_r) return n_r.error();
        const int n = *n_r;
        const std::uint32_t seed = static_cast<std::uint32_t>(std::max(0, req.option_int("seed", 42)));
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> u(0.0, 1.0);

        PlotSeries s;
        s.name = kind == "fern" ? "Barnsley Fern" : "Sierpinski Triangle";
        s.kind = PlotKind::Scatter;
        s.marker_size = 2.0;
        s.color = kind == "fern" ? "#16A34A" : "#2563EB";
        s.x.reserve(static_cast<std::size_t>(n));
        s.y.reserve(static_cast<std::size_t>(n));

        double x = 0.0, y = 0.0;
        for (int i = 0; i < n; ++i) {
            const double p = u(rng);
            double nx = 0.0, ny = 0.0;
            if (kind == "fern") {
                if (p < 0.01) { nx = 0.0; ny = 0.16 * y; }
                else if (p < 0.86) { nx = 0.85 * x + 0.04 * y; ny = -0.04 * x + 0.85 * y + 1.6; }
                else if (p < 0.93) { nx = 0.20 * x - 0.26 * y; ny = 0.23 * x + 0.22 * y + 1.6; }
                else { nx = -0.15 * x + 0.28 * y; ny = 0.26 * x + 0.24 * y + 0.44; }
            } else {
                if (p < 1.0 / 3.0) { nx = 0.5 * x; ny = 0.5 * y; }
                else if (p < 2.0 / 3.0) { nx = 0.5 * x + 0.5; ny = 0.5 * y; }
                else { nx = 0.5 * x + 0.25; ny = 0.5 * y + 0.4330127; }
            }
            x = nx; y = ny;
            s.x.push_back(x);
            s.y.push_back(y);
        }

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Fractal Summary";
        tbl.headers = {"Property", "Value"};
        tbl.rows = {
            {"Fractal Preset", s.name},
            {"Points Generated", static_cast<std::int64_t>(n)}
        };
        if (kind == "sierpinski") tbl.rows.push_back({"Hausdorff Dimension (exact)", std::log(3.0) / std::log(2.0)});

        PlotSpec p;
        p.key = "plot";
        p.title = "Probabilistic Fractal: " + s.name;
        p.kind = PlotKind::Scatter;
        p.x_label = "X";
        p.y_label = "Y";
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "STATLETFRACTAL";
        out.title = p.title;
        out.scalars["n_points"] = static_cast<double>(n);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Generated " + std::to_string(n) + " points of the " + kind + " IFS fractal.";
        return out;
    }
};

// ============================================================================
// 5. STATLETHISTOGRAM — Interactive Histogram (Statlet)
// ============================================================================
class StatletHistogramProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETHISTOGRAM", "Interactive Histogram (Statlet)", "Statlets/One-Variable/Interactive Histogram", "Statlets",
                         "Histogram with adjustable bin count, KDE curve, and normality test.",
                         {"statlet", "histogram", "kde"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric column", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {{"bins", "Bins", OptionKind::Int, 10, 0, 200, true, {}, "Number of histogram bins (0=auto)"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Distribution Table", OutputKind::Table, true, {}},
            {"normality", "Normality Tests", OutputKind::Table, true, {}},
            {"plot", "Interactive Histogram", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        if (col->values.size() < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=2 observations.");
        const auto bins = bounded_int(req, "bins", 10, 0, 200);
        if (!bins) return bins.error();
        const auto s = st::math::compute_summary_stats(col->values);
        const auto h = st::math::compute_histogram(col->values, *bins);
        const auto kde = st::math::compute_kde(col->values, 80);

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Histogram Bins";
        tbl.headers = {"Lower", "Upper", "Count", "Rel. Freq. (%)"};
        for (std::size_t i = 0; i < h.counts.size(); ++i) {
            tbl.rows.push_back({h.edges[i], h.edges[i + 1], static_cast<std::int64_t>(h.counts[i]), 100.0 * h.rel_freq[i]});
        }

        PlotSpec p;
        p.key = "plot";
        p.title = "Interactive Histogram: " + col->name;
        p.kind = PlotKind::Histogram;
        PlotSeries bars;
        bars.name = "Histogram";
        bars.kind = PlotKind::Histogram;
        bars.x = h.midpoints;
        for (std::size_t c : h.counts) bars.y.push_back(static_cast<double>(c));
        PlotSeries ks;
        ks.name = "KDE";
        ks.kind = PlotKind::Line;
        ks.show_markers = false;
        ks.show_line = true;
        ks.color = "#DC2626";
        ks.x = kde.x;
        const double sc = static_cast<double>(s.count) * h.bin_width;
        for (double d : kde.density) ks.y.push_back(d * sc);
        p.series.push_back(std::move(bars));
        if (!is_constant(col->values)) p.series.push_back(std::move(ks));

        ProcedureOutput out;
        out.procedure_id = "STATLETHISTOGRAM";
        note_dropped(out, col->missing_count);
        out.title = p.title;
        out.scalars["mean"] = s.mean;
        out.scalars["stddev"] = s.stddev;
        out.scalars["nbins"] = static_cast<double>(h.counts.size());
        const auto nt = normality_tests(col->values);
        if (!nt.note.empty()) out.warnings.push_back(nt.note);
        TableOutput norm;
        norm.key = "normality";
        norm.title = "Normality Tests";
        norm.headers = {"Test", "Statistic", "p-value"};
        norm.rows = {{"Shapiro-Wilk W", nt.w, nt.w_p}, {"Anderson-Darling A2*", nt.a2_star, nt.a2_p}};
        out.tables.push_back(std::move(tbl));
        out.tables.push_back(std::move(norm));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Interactive histogram of " + col->name + " (" + std::to_string(h.counts.size()) + " bins).";
        return out;
    }
};

// ============================================================================
// 6. STATLETKRIGING — Kriging Statlet
// ============================================================================
class StatletKrigingProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETKRIGING", "Kriging Statlet", "Statlets/Spatial/Kriging", "Statlets",
                         "Ordinary kriging of a spatial variable: sample variogram, fitted variogram model, and maps of the estimate and its variance.",
                         {"statlet", "kriging", "spatial", "geostat"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Coordinate", InputKind::NumericColumn, true, "Easting / X", {}},
            {"Y", "Y Coordinate", InputKind::NumericColumn, true, "Northing / Y", {}},
            {"Z", "Variable (Z)", InputKind::NumericColumn, true, "Measured value", {}},
            {"XBoundary", "X Boundaries", InputKind::NumericColumn, false, "Corner points of the region along X, in order", {}},
            {"YBoundary", "Y Boundaries", InputKind::NumericColumn, false, "Corner points of the region along Y, in order", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        const auto automatic = [](const char* key, const char* label, const char* text) {
            return OptionSpec{key, label, OptionKind::Double, nullptr, 0.0, 0.0, false, {}, text};
        };
        return {
            {"grid_size", "Grid Size", OptionKind::Int, 18, 5, 50, true, {}, "Grid points per axis, if no response increment is given"},
            {"nugget", "Nugget", OptionKind::Double, -1.0, -1.0, 1e9, false, {}, "Negative: estimate from the data"},
            {"sill", "Sill", OptionKind::Double, -1.0, -1.0, 1e9, false, {}, "Negative: estimate from the data"},
            {"range", "Range", OptionKind::Double, -1.0, -1.0, 1e9, false, {}, "Negative: estimate from the data"},
            {"variogram", "Variogram Model", OptionKind::Enum, "Spherical", 0, 0, false,
             {"Circular", "Exponential", "Gaussian", "Pentaspherical", "Power", "Spherical"}, "Model fitted to the sample variogram"},
            {"weights", "Variogram Weights", OptionKind::Enum, "CountsAndModel", 0, 0, false,
             {"None", "Counts", "Model", "CountsAndModel", "CountsSampleAndModel"}, "Weights of the least squares fit"},
            {"include_nugget", "Include Nugget", OptionKind::Bool, true, 0, 0, false, {}, "If not, the variogram passes through the origin"},
            automatic("lag_increment", "Variogram Increment", "Distance between variogram estimates. Unset: 15 classes, each at the mean distance of its pairs"),
            automatic("max_lag", "Variogram Max Lag", "Unset: half the diagonal of the area"),
            automatic("response_increment", "Response Increment", "Distance between response estimates in X and Y. Unset: from the grid size"),
            automatic("max_radius", "Max Radius", "Only observations within this distance are used. Unset: no limit"),
            {"max_points", "Max Points", OptionKind::Int, nullptr, 1, 1000, true, {},
             "Unset: all points up to 250 data points, 64 beyond that or with another neighbourhood setting"},
            {"min_points", "Min Points", OptionKind::Int, nullptr, 1, 1000, true, {},
             "Nearest points used even if they lie outside the maximum radius. Unset: 1"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"variogram", "Variogram Parameters", OutputKind::Table, true, {}},
            {"location_plot", "2-D Location Plot", OutputKind::Plot, true, {}},
            {"scatter3d", "3-D Scatterplot", OutputKind::Plot, false, {}},
            {"variogram_plot", "Variogram", OutputKind::Plot, true, {}},
            {"estimate", "Kriging Estimate", OutputKind::Plot, true, {}},
            {"estimate_surface", "3-D Response Map", OutputKind::Plot, false, {}},
            {"variance", "Kriging Variance", OutputKind::Plot, true, {}},
            {"variance_surface", "3-D Variance Map", OutputKind::Plot, false, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y"}), pick_input(req, {"Z", "Data"})});
        if (!mn) return mn.error();
        const auto invalid = [](std::string text) { return st::core::make_error(st::core::ErrorCode::InvalidArgument, std::move(text)); };
        const auto g_r = bounded_int(req, "grid_size", 18, 5, 50);
        if (!g_r) return g_r.error();
        for (const char* key : {"lag_increment", "max_lag", "response_increment", "max_radius"}) {
            if (!(req.option_double(key, 1.0) > 0.0)) return invalid(std::string(key) + " must be positive.");
        }
        ProcedureOutput out;
        note_dropped(out, mn->dropped_rows);

        // ---- Data and region
        const auto xb = resolve_optional(db, req, {"XBoundary"}), yb = resolve_optional(db, req, {"YBoundary"});
        if (!xb) return xb.error();
        if (!yb) return yb.error();
        if ((*xb == nullptr) != (*yb == nullptr)) return invalid("The boundary of the region needs both an X and a Y column.");
        st::math::KrigingRegion region;
        if (*xb) {
            std::vector<double> bx, by;
            for (std::size_t r = 0; r < (*xb)->size(); ++r) bx.push_back((*xb)->as_double(r));
            for (std::size_t r = 0; r < (*yb)->size(); ++r) by.push_back((*yb)->as_double(r));
            auto made = st::math::make_kriging_region(bx, by);
            if (!made) return made.error();
            region = std::move(*made);
            if (region.was_open) out.warnings.push_back("The last boundary point differs from the first one; the polygon was closed with a straight line.");
        }
        st::math::OrdinaryKriging engine;
        engine.x = mn->cols[0];
        engine.y = mn->cols[1];
        engine.z = mn->cols[2];
        if (const auto merged = st::math::merge_same_locations(engine.x, engine.y, engine.z); merged > 0) {
            out.warnings.push_back(std::to_string(merged) + " point(s) share a location with another one; each such location was replaced by its mean value.");
        }
        const std::size_t n = engine.x.size();
        if (n < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "At least 3 points at different locations are required for kriging.");
        if (n > 50000) return invalid("The Kriging Statlet handles at most 50000 points.");
        if (is_constant(engine.x) || is_constant(engine.y)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Kriging needs locations that vary in both X and Y.");
        }
        const auto sx = st::math::compute_summary_stats(engine.x), sy = st::math::compute_summary_stats(engine.y),
                   sz = st::math::compute_summary_stats(engine.z);
        const double span = std::hypot(sx.range, sy.range);
        const bool flat = is_constant(engine.z);

        // ---- Grid over the region, or over the data
        const double by_increment = req.option_double("response_increment", 0.0);
        const auto axis = [&](const std::vector<double>& corners, double lo, double hi) {
            if (!corners.empty()) {
                lo = *std::min_element(corners.begin(), corners.end());
                hi = *std::max_element(corners.begin(), corners.end());
            }
            std::vector<double> at;
            const double steps = by_increment > 0.0 ? std::floor((hi - lo) / by_increment * (1.0 + 1e-12)) : *g_r - 1.0;
            if (steps > 499.0) return at;
            for (int i = 0; i <= static_cast<int>(steps); ++i) at.push_back(lo + (by_increment > 0.0 ? by_increment * i : (hi - lo) * i / steps));
            return at;
        };
        const auto gx = axis(region.x, sx.minimum, sx.maximum), gy = axis(region.y, sy.minimum, sy.maximum);
        if (gx.empty() || gy.empty() || gx.size() * gy.size() > 100000) {
            return invalid("The response increment is too small: the grid can have at most 500 values per axis and 100000 points.");
        }

        // ---- Variogram
        const std::string model_name = req.option_str("variogram", "Spherical"), weight_name = req.option_str("weights", "CountsAndModel");
        const bool power = model_name == "Power";
        const double nugget_in = req.option_double("nugget", -1.0), sill_in = req.option_double("sill", -1.0), range_in = req.option_double("range", -1.0);
        if (power && (sill_in > 0.0 || range_in > 0.0)) return invalid("The power function has no sill or range.");
        st::math::VariogramRequest vr;
        vr.model = to_lower_ascii(model_name);
        vr.weights = to_lower_ascii(weight_name);
        if (nugget_in >= 0.0) vr.nugget = nugget_in;
        else if (req.option_bool("include_nugget", true)) vr.nugget.reset();
        if (nugget_in > 0.0 && !req.option_bool("include_nugget", true)) return invalid("A nugget was entered, but the model is set to have none.");
        if (sill_in > 0.0) vr.sill = sill_in;
        if (range_in > 0.0) vr.range = range_in;
        vr.allow_pure_nugget = true;
        if (vr.nugget && vr.sill && *vr.nugget >= *vr.sill) {
            return invalid("Nugget (" + fmt_num(nugget_in) + ") must be smaller than the sill (" + fmt_num(sill_in) + ").");
        }
        const double max_lag = req.option_double("max_lag", 0.5 * span), lag_increment = req.option_double("lag_increment", 0.0);
        if (lag_increment > max_lag) return invalid("The variogram increment is larger than the maximum lag.");
        if (lag_increment > 0.0 && max_lag / lag_increment > 1000.0) return invalid("The variogram can have at most 1000 lags; use a larger increment.");
        const auto lags = st::math::sample_variogram(engine.x, engine.y, engine.z, max_lag, lag_increment, job);
        double pairs = 0.0;
        for (const auto& l : lags) pairs += l.pairs;
        const bool entered = vr.nugget && vr.sill && vr.range;
        st::math::VariogramFit fit;
        bool fitted = false;
        if (!entered && !flat && lags.size() >= 4 && pairs >= 30.0) {
            if (auto f = st::math::fit_variogram(lags, vr, max_lag)) {
                fit = std::move(*f);
                fitted = true;
                if (fit.params.scale == 0.0) {
                    out.warnings.push_back("The sample variogram shows no spatial correlation: only a nugget was fitted, and the range has no meaning.");
                } else if (fit.at_largest_range && !power) {
                    out.warnings.push_back("The sample variogram does not level off, so the fitted range is only the largest value tried and the sill is uncertain.");
                }
            }
        }
        if (!fitted) {
            const double sill = vr.sill.value_or(sz.variance), nugget = vr.nugget.value_or(0.1 * sill);
            if (!flat && nugget >= sill) return invalid("Nugget (" + fmt_num(nugget) + ") must be smaller than the sill (" + fmt_num(sill) + ").");
            fit.params = {vr.model, nugget, power ? (sill - nugget) / (0.5 * span) : sill - nugget, vr.range.value_or(power ? 1.0 : 0.5 * span)};
            if (!flat && !lags.empty()) st::math::assess_variogram(lags, fit);
        }
        const auto& vp = fit.params;

        // ---- Estimates
        engine.params = vp;
        engine.level = power ? vp.gamma(std::hypot(std::max(sx.maximum, gx.back()) - std::min(sx.minimum, gx.front()),
                                                   std::max(sy.maximum, gy.back()) - std::min(sy.minimum, gy.front())))
                             : vp.sill();
        engine.global_limit = 250;
        engine.max_radius = req.option_double("max_radius", std::numeric_limits<double>::infinity());
        const int max_points = req.option_int("max_points", 0), min_points = req.option_int("min_points", 0);
        engine.search = std::isfinite(engine.max_radius) || max_points > 0 || min_points > 0;
        engine.min_points = static_cast<std::size_t>(std::max(1, min_points));
        engine.max_points = max_points > 0 ? static_cast<std::size_t>(max_points) : std::max<std::size_t>(64, engine.min_points);
        if (engine.min_points > engine.max_points) return invalid("The minimum number of points is larger than the maximum.");
        const std::size_t neighbours = engine.local() ? std::min(n, engine.max_points) : n;
        if (engine.search && static_cast<double>(gx.size() * gy.size()) * std::pow(static_cast<double>(neighbours), 3) > 2e12) {
            return invalid("Too many points per estimate for this grid; reduce the maximum number of points or the grid.");
        }
        if (!flat) engine.fit();
        std::vector<std::vector<double>> z_hat(gy.size(), std::vector<double>(gx.size(), std::numeric_limits<double>::quiet_NaN())), variance = z_hat;
        bool any = false;
        for (std::size_t j = 0; j < gy.size(); ++j) {
            for (std::size_t i = 0; i < gx.size(); ++i) {
                if (i % 16 == 0) job.throw_if_cancelled();
                if (!region.contains(gx[i], gy[j])) continue;
                const auto [est, var] = flat ? std::pair{sz.mean, 0.0} : engine.predict(gx[i], gy[j]);
                if (!std::isfinite(est)) return st::core::make_error(st::core::ErrorCode::SingularMatrix, "The kriging system could not be solved.");
                z_hat[j][i] = est;
                variance[j][i] = var;
                any = true;
            }
        }
        if (!any) out.warnings.push_back("No grid point lies inside the boundary; use a finer grid.");

        TableOutput tbl;
        tbl.key = "variogram";
        tbl.title = model_name + " Variogram Model";
        tbl.headers = {"Parameter", "Value"};
        tbl.rows = {
            {"Input Points", static_cast<std::int64_t>(mn->row_indices.size())},
            {engine.search ? "Most Points Used per Grid Node" : "Points Used per Grid Node", static_cast<std::int64_t>(neighbours)},
            {"Automatic Parameters", entered ? "None (all entered)" : fitted ? "Fitted (weighted least squares)" : "Default values (not fitted)"},
            {"Nugget", vp.nugget}
        };
        if (power) {
            tbl.rows.push_back({"Factor", vp.scale});
            tbl.rows.push_back({"Exponent", vp.range});
        } else {
            tbl.rows.push_back({"Sill", vp.sill()});
            tbl.rows.push_back({"Range", vp.range});
        }
        tbl.rows.push_back({"R-Squared (%)", 100.0 * fit.r_squared});
        tbl.rows.push_back({"RMSE", fit.rmse});
        if (fitted) tbl.footnotes.push_back("Weights of the variogram fit: " + weight_name + ".");

        const std::string params = "nugget=" + fmt_num(vp.nugget, 3) + (power ? ", factor=" + fmt_num(vp.scale, 3) + ", exponent=" + fmt_num(vp.range, 3)
                                                                              : ", sill=" + fmt_num(vp.sill(), 3) + ", range=" + fmt_num(vp.range, 3));
        const auto new_plot = [&](const char* key, std::string title, PlotKind kind) {
            PlotSpec p;
            p.key = key;
            p.title = std::move(title);
            p.kind = kind;
            p.x_label = mn->names[0];
            p.y_label = mn->names[1];
            return p;
        };
        const auto new_series = [](std::string name, PlotKind kind, std::vector<double> xs, std::vector<double> ys, const char* color) {
            PlotSeries s;
            s.name = std::move(name);
            s.kind = kind;
            s.x = std::move(xs);
            s.y = std::move(ys);
            s.show_line = kind == PlotKind::Line;
            s.show_markers = !s.show_line;
            s.color = color;
            return s;
        };
        if (req.output_enabled("location_plot")) {
            PlotSpec p = new_plot("location_plot", "2-D Location Plot", PlotKind::Scatter);
            p.series.push_back(new_series("Observations", PlotKind::Scatter, engine.x, engine.y, "#2563EB"));
            if (!region.x.empty()) {
                auto edge = new_series("Boundary", PlotKind::Line, region.x, region.y, "#64748B");
                edge.x.push_back(region.x.front());
                edge.y.push_back(region.y.front());
                p.series.push_back(std::move(edge));
            }
            out.plots.push_back(std::move(p));
        }
        if (req.output_enabled("scatter3d", false)) {
            PlotSpec p = new_plot("scatter3d", "3-D Scatterplot of " + mn->names[2], PlotKind::Bubble);
            p.z_label = mn->names[2];
            auto s = new_series(mn->names[2], PlotKind::Bubble, engine.x, engine.y, "#2563EB");
            s.z = engine.z;
            for (double v : s.z) s.size.push_back(6.0 + 18.0 * (flat ? 0.0 : (v - sz.minimum) / sz.range));
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }
        if (req.output_enabled("variogram_plot") && !lags.empty()) {
            PlotSpec p = new_plot("variogram_plot", "Variogram - " + model_name + ": " + params, PlotKind::Scatter);
            p.x_label = "Lag distance";
            p.y_label = "Variance";
            std::vector<double> h, gamma, mh, mg;
            for (const auto& l : lags) {
                h.push_back(l.h);
                gamma.push_back(l.gamma);
            }
            for (int i = 0; i <= 60; ++i) {
                mh.push_back(max_lag * i / 60.0);
                mg.push_back(vp.gamma(mh.back()));
            }
            p.series.push_back(new_series("Sample", PlotKind::Scatter, std::move(h), std::move(gamma), "#2563EB"));
            p.series.push_back(new_series("Model", PlotKind::Line, std::move(mh), std::move(mg), "#DC2626"));
            out.plots.push_back(std::move(p));
        }
        const auto map = [&](const char* key, const std::string& title, PlotKind kind, const std::vector<std::vector<double>>& values) {
            PlotSpec p = new_plot(key, title + mn->names[2], kind);
            p.matrix = values;
            for (double v : gx) p.col_labels.push_back(fmt_num(v, 4));
            for (double v : gy) p.row_labels.push_back(fmt_num(v, 4));
            out.plots.push_back(std::move(p));
        };
        if (req.output_enabled("estimate")) map("estimate", "Ordinary Kriging Estimate: ", PlotKind::Contour, z_hat);
        if (req.output_enabled("estimate_surface", false)) map("estimate_surface", "3-D Response Map: ", PlotKind::Surface3D, z_hat);
        if (req.output_enabled("variance")) map("variance", "Kriging Estimation Variance: ", PlotKind::Heatmap, variance);
        if (req.output_enabled("variance_surface", false)) map("variance_surface", "3-D Variance Map: ", PlotKind::Surface3D, variance);

        out.procedure_id = "STATLETKRIGING";
        if (!fitted && !entered) {
            out.warnings.push_back("A variogram could not be fitted (too few pairs or no variation in Z); parameters left on automatic are rough defaults.");
        }
        out.title = "Kriging Statlet: " + mn->names[2];
        out.scalars["nugget"] = vp.nugget;
        if (power) {
            out.scalars["power_factor"] = vp.scale;
            out.scalars["power_exponent"] = vp.range;
        } else {
            out.scalars["sill"] = vp.sill();
            out.scalars["range"] = vp.range;
        }
        out.scalars["variogram_r2"] = fit.r_squared;
        out.scalars["variogram_rmse"] = fit.rmse;
        out.tables.push_back(std::move(tbl));
        out.analysis_summary = "Ordinary kriging completed on " + std::to_string(gx.size()) + "x" + std::to_string(gy.size()) + " grid (" + params + ").";
        return out;
    }
};

// ============================================================================
// 7. STATLETMVIOLIN — Multiple Violin Plot Statlet
// ============================================================================
class StatletMviolinProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETMVIOLIN", "Multiple Violin Plot Statlet", "Statlets/Multiple-Sample/Multiple Violin Plot", "Statlets",
                         "Compares mirrored kernel density violins across multiple numeric columns or grouped samples.",
                         {"statlet", "violin", "multi", "kde"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Columns", InputKind::NumericColumnList, true, "One or more numeric columns", {}},
            {"Group", "Group Column", InputKind::AnyColumn, false, "Optional grouping column", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Group Summaries", OutputKind::Table, true, {}},
            {"plot", "Multiple Violin Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto dlist = pick_input_list(req, {"Data", "Columns"});
        const auto gname = pick_input(req, {"Group", "Factor"});
        std::vector<std::pair<std::string, std::vector<double>>> sets;
        std::vector<std::string> notes;
        std::size_t missing = 0;
        auto add = [&](const std::string& name, const std::vector<double>& v) {
            if (v.size() < 2 || is_constant(v)) {
                notes.push_back("'" + name + "' has fewer than 2 different values and is not drawn: no density can be estimated.");
            } else {
                sets.emplace_back(name, v);
            }
        };
        if (!gname.empty() && dlist.size() == 1) {
            auto gd = get_grouped_numeric(db, req, dlist[0], gname);
            if (!gd) return gd.error();
            missing = gd->missing_count;
            for (const auto& k : gd->order) add(k, gd->groups.at(k));
        } else {
            for (const auto& cn : dlist) {
                auto c = get_numeric_col(db, req, cn);
                if (!c) return c.error();
                missing += c->missing_count;
                add(c->name, c->values);
            }
        }
        if (sets.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid groups for violin plot.");

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Violin Group Summary";
        tbl.headers = {"Group", "n", "Q1", "Median", "Q3", "Mean", "IQR"};
        PlotSpec p;
        p.key = "plot";
        p.title = "Multiple Violin Plot";
        p.kind = PlotKind::Violin;
        for (std::size_t i = 0; i < sets.size(); ++i) {
            const auto s = st::math::compute_summary_stats(sets[i].second);
            const auto kde = st::math::compute_kde(sets[i].second, 64);
            tbl.rows.push_back({sets[i].first, static_cast<std::int64_t>(s.count), s.q1, s.median, s.q3, s.mean, s.iqr});
            PlotSeries v;
            v.name = sets[i].first;
            v.kind = PlotKind::Violin;
            v.x = kde.x;
            v.y = kde.density;
            v.lower = {s.q1};
            v.upper = {s.q3};
            v.extra = {s.median};
            double lo = s.q1, hi = s.q3;
            whisker_ends(sets[i].second, s.q1, s.q3, lo, hi);
            v.size = {lo};
            v.z = {hi};
            v.color = palette_color(i);
            p.series.push_back(std::move(v));
        }

        ProcedureOutput out;
        out.procedure_id = "STATLETMVIOLIN";
        out.warnings = std::move(notes);
        note_dropped(out, missing);
        out.title = p.title;
        out.scalars["n_groups"] = static_cast<double>(sets.size());
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Multiple violin plot comparing " + std::to_string(sets.size()) + " group(s).";
        return out;
    }
};

// ============================================================================
// 8. STATLETOHLC — Open-High-Low-Close Candlestick Plot (Statlet)
// ============================================================================
class StatletOhlcProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETOHLC", "OHLC Candlestick Plot (Statlet)", "Statlets/Time Series/OHLC Candlestick", "Statlets",
                         "Financial Open-High-Low-Close candlestick chart with moving average overlay.",
                         {"statlet", "ohlc", "candlestick", "finance"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Open", "Open", InputKind::NumericColumn, true, "Opening price", {}},
            {"High", "High", InputKind::NumericColumn, true, "High price", {}},
            {"Low", "Low", InputKind::NumericColumn, true, "Low price", {}},
            {"Close", "Close", InputKind::NumericColumn, true, "Closing price", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"ma_span", "Moving Average Span", OptionKind::Int, 5, 1, 100, true, {}, "Close SMA period"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "OHLC Summary", OutputKind::Table, true, {}},
            {"plot", "Candlestick Chart", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"Open"}), pick_input(req, {"High"}),
                                              pick_input(req, {"Low"}), pick_input(req, {"Close"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No OHLC rows.");

        const auto span_r = bounded_int(req, "ma_span", 5, 1, 100);
        if (!span_r) return span_r.error();
        const int span = *span_r;
        std::size_t outside = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double op = mn->cols[0][i], hi = mn->cols[1][i], lo = mn->cols[2][i], cl = mn->cols[3][i];
            if (hi < lo) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "High is below Low in row " + std::to_string(mn->row_indices[i] + 1) + ".");
            }
            if (std::max(op, cl) > hi || std::min(op, cl) < lo) ++outside;
        }
        const auto sma = static_cast<std::size_t>(span) <= n ? st::math::simple_moving_average(mn->cols[3], span) : std::vector<double>(n, kNaN);
        const auto sc = st::math::compute_summary_stats(mn->cols[3]);

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "OHLC Summary";
        tbl.headers = {"Metric", "Value"};
        tbl.rows = {
            {"Periods", static_cast<std::int64_t>(n)},
            {"Close Mean", sc.mean}, {"Close Min", sc.minimum}, {"Close Max", sc.maximum},
            {"Net Change", mn->cols[3].back() - mn->cols[0].front()}
        };

        PlotSpec p;
        p.key = "plot";
        p.title = "OHLC Candlestick Plot";
        p.kind = PlotKind::Candlestick;
        p.x_label = "Period";
        p.y_label = "Price";
        PlotSeries s;
        s.name = "OHLC";
        s.kind = PlotKind::Candlestick;
        for (std::size_t i = 0; i < n; ++i) s.x.push_back(static_cast<double>(i + 1));
        s.extra = mn->cols[0];
        s.upper = mn->cols[1];
        s.lower = mn->cols[2];
        s.y = mn->cols[3];
        p.series.push_back(std::move(s));

        PlotSeries ma;
        ma.name = "SMA(" + std::to_string(span) + ")";
        ma.kind = PlotKind::Line;
        ma.show_markers = false;
        ma.show_line = true;
        ma.color = "#DC2626";
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isfinite(sma[i])) {
                ma.x.push_back(static_cast<double>(i + 1));
                ma.y.push_back(sma[i]);
            }
        }
        if (!ma.x.empty()) p.series.push_back(std::move(ma));

        ProcedureOutput out;
        out.procedure_id = "STATLETOHLC";
        note_dropped(out, mn->dropped_rows);
        if (outside > 0) out.warnings.push_back(std::to_string(outside) + " period(s) have an open or close outside the high-low range.");
        if (static_cast<std::size_t>(span) > n) out.warnings.push_back("The moving average span is longer than the series; no average is drawn.");
        out.title = p.title;
        out.scalars["close_mean"] = sc.mean;
        out.scalars["net_change"] = mn->cols[3].back() - mn->cols[0].front();
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "OHLC candlestick chart over " + std::to_string(n) + " periods" + (static_cast<std::size_t>(span) <= n ? " with SMA(" + std::to_string(span) + ")." : std::string("."));
        return out;
    }
};

// ============================================================================
// 9. STATLETREGRESSION — Curve-Fitting Statlet
// ============================================================================
class StatletRegressionProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETREGRESSION", "Curve-Fitting Statlet", "Statlets/Regression/Curve-Fitting", "Statlets",
                         "Linear and nonlinear curve fitting across 10 candidate regression models.",
                         {"statlet", "regression", "curvefit"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Response", {}},
            {"X", "X Variable", InputKind::NumericColumn, true, "Predictor", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"model", "Model", OptionKind::Enum, "best", 0, 0, false,
                 {"best", "linear", "quadratic", "exponential", "logarithmic", "power", "sqrt_x", "reciprocal_x", "reciprocal_y", "double_reciprocal", "s_curve"},
                 "Regression curve model"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"fit", "Model Fit Table", OutputKind::Table, true, {}},
            {"plot", "Fitted Curve", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y", "Data"})});
        if (!mn) return mn.error();
        if (mn->row_indices.size() < 4) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=4 pairs.");
        if (is_constant(mn->cols[0]) || is_constant(mn->cols[1])) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "X and Y must both vary to fit a curve.");
        }
        const std::string model_opt = to_lower_ascii(req.option_str("model", "best"));
        CurveFitResult best;
        if (model_opt == "best") {
            auto lib = fit_curve_library(mn->cols[0], mn->cols[1]);
            if (lib.empty()) return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "No valid curve fit.");
            best = lib.front();
        } else {
            best = evaluate_single_curve(model_opt, mn->cols[0], mn->cols[1]);
            if (best.equation.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Model not valid for data domain: " + model_opt);
        }

        TableOutput tbl;
        tbl.key = "fit";
        tbl.title = "Selected Curve Fit: " + best.model_name;
        tbl.headers = {"Metric", "Value"};
        tbl.rows = {
            {"Model", best.model_name}, {"Equation", best.equation},
            {"R-Squared", best.r_squared}, {"Adj. R-Squared", best.adj_r_squared},
            {"RMSE", best.rmse}, {"F-statistic", best.f_stat}, {"p-value", best.p_value}
        };

        std::vector<std::pair<double, double>> pts;
        for (std::size_t i = 0; i < mn->cols[0].size(); ++i) pts.emplace_back(mn->cols[0][i], best.fitted[i]);
        std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

        PlotSpec p;
        p.key = "plot";
        p.title = best.model_name + " Fit: " + mn->names[1] + " vs " + mn->names[0];
        p.kind = PlotKind::Scatter;
        p.x_label = mn->names[0];
        p.y_label = mn->names[1];
        PlotSeries obs; obs.name = "Observed"; obs.x = mn->cols[0]; obs.y = mn->cols[1];
        PlotSeries line; line.name = best.model_name; line.kind = PlotKind::Line;
        line.show_markers = false; line.show_line = true; line.color = "#DC2626";
        for (const auto& [xv, yv] : pts) { line.x.push_back(xv); line.y.push_back(yv); }
        p.series.push_back(std::move(obs));
        p.series.push_back(std::move(line));

        ProcedureOutput out;
        out.procedure_id = "STATLETREGRESSION";
        note_dropped(out, mn->dropped_rows);
        out.title = p.title;
        out.scalars["r_squared"] = best.r_squared;
        out.scalars["rmse"] = best.rmse;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Curve-fitting statlet: " + best.model_name + " (" + best.equation + ", R^2=" + fmt_num(best.r_squared, 4) + ").";
        return out;
    }
};

// ============================================================================
// 10. STATLETSAMSIZE — Sample Size Determination Statlet
// ============================================================================
class StatletSamSizeProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETSAMSIZE", "Sample Size Determination Statlet", "Statlets/Design/Sample Size Determination", "Statlets",
                         "Sample size from the width of a confidence interval or the power of a test: means, sigmas, proportions, rates, correlation and capability indices.",
                         {"statlet", "sample-size", "power"});
    }
    std::vector<InputFieldSpec> inputs() const override { return {}; }
    std::vector<OptionSpec> options() const override {
        return {
            {"parameter", "Parameter", OptionKind::Enum, "means", 0, 0, false,
             {"means", "sigma", "proportion", "rate", "sigma ratio", "two proportions", "two rates", "several means",
              "correlation", "Cp", "Cpk", "Cpm"}, "Parameter to be estimated or tested; 'means' covers one and two samples"},
            {"goal", "Base Sample Size On", OptionKind::Enum, "power", 0, 0, false, {"power", "absolute error", "relative error", "user input n"},
             "user input n: power and confidence limits for a given n. For 'means' the other goals are all shown; capability indices always use the relative error"},
            {"n", "Sample Size (n)", OptionKind::Int, 30, 2, 1000000000, true, {}, "Given sample size for 'user input n'; size of the first sample when two are compared"},
            {"first_percent", "Percent of Data in First Sample", OptionKind::Double, 50.0, 1.0, 99.0, true, {}, "Two samples only; 50 = equal sizes"},
            {"null_value", "Null Hypothesis / Assumed Value", OptionKind::Double, nullptr, 0, 0, false, {},
             "Mean, proportion, rate, correlation, sigma ratio or Cpk; the common proportion or rate when two samples are compared"},
            {"relative_error", "Relative Error (%)", OptionKind::Double, 10.0, 0.01, 99.0, true, {}, "Largest error in percent of the parameter"},
            {"samples", "Samples", OptionKind::Int, 3, 3, 200, true, {}, "Number of samples for 'several means'"},
            {"shift", "Shift (Cpm)", OptionKind::Double, 0.0, 0.0, 100.0, true, {}, "Distance between mean and target, in sigmas"},
            {"sigma", "Std. Dev. (sigma)", OptionKind::Double, 10.0, 1e-6, 1e9, true, {}, "Estimated population SD"},
            {"delta", "Detectable Shift / Margin", OptionKind::Double, 5.0, 1e-6, 1e9, true, {}, "Difference to detect, or largest absolute error"},
            {"alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.5, true, {}, "Type I error rate"},
            {"power", "Power (1 - beta)", OptionKind::Double, 0.80, 0.5, 0.999, true, {}, "Probability of rejecting H0 when the shift is real"},
            {"use_z", "Use z (sigma known)", OptionKind::Bool, false, 0, 0, false, {}, "Normal instead of Student's t distribution"},
            {"alternative", "Type", OptionKind::Enum, "two-sided", 0, 0, false, {"two-sided", "one-sided", "lower", "upper"},
             "Type of test and confidence bound; one-sided means upper where the direction matters"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Sample Size Table", OutputKind::Table, true, {}},
            {"power_curve", "Power Curve", OutputKind::Plot, true, {}},
            {"mean_curve", "Power against the True Mean", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook&,
                                          const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        const std::string parameter = to_lower_ascii(req.option_str("parameter", "means"));
        const double sigma = req.option_double("sigma", 10.0);
        const double delta = req.option_double("delta", 5.0);
        const double alpha = req.option_double("alpha", 0.05);
        const double power = req.option_double("power", 0.80);
        const bool use_z = req.option_bool("use_z", false);
        std::string type = to_lower_ascii(req.option_str("alternative", "two-sided"));
        const bool lower = type == "lower";
        if (lower || type == "upper") type = "one-sided";
        auto bad = [](const char* msg) { return st::core::make_error(st::core::ErrorCode::InvalidArgument, msg); };
        if (!(sigma > 0.0) || !std::isfinite(sigma)) return bad("Sigma must be positive.");
        if (!(delta > 0.0) || !std::isfinite(delta)) return bad("The detectable shift must be positive.");
        if (!(alpha > 0.0 && alpha <= 0.5)) return bad("Alpha must be between 0 and 0.5.");
        if (!(power >= 0.5 && power < 1.0)) return bad("Power must be at least 0.5 and below 1.");
        if (type != "two-sided" && type != "one-sided") return bad("Type must be two-sided, one-sided, lower or upper.");
        const double tail = type == "two-sided" ? 0.5 * alpha : alpha;
        const double first = 0.01 * req.option_double("first_percent", 50.0);
        if (!(first >= 0.01 && first <= 0.99)) return bad("The percent of data in the first sample must be between 1 and 99.");
        double given = kNaN;
        if (to_lower_ascii(req.option_str("goal", "power")) == "user input n") {
            const auto n = bounded_int(req, "n", 30, 2, 1000000000);
            if (!n) return n.error();
            given = *n;
        }
        const Setup setup{sigma, delta, alpha, power, type == "two-sided", lower, given, first};
        if (parameter != "means") return other_parameter(parameter, req, job, setup);
        const double effect = delta / sigma;

        // Student's t shifted by the standardized difference, the calculation of the reference documentation.
        auto cdf = [use_z](double x, double df) { return use_z ? st::math::normal_cdf(x) : st::math::t_cdf(x, df); };
        auto quant = [&](double df) { return use_z ? -st::math::normal_quantile(tail) : -st::math::t_quantile(tail, df); };
        // samples = 1 or 2; n per sample.
        auto power_for = [&](double shift, double df) {
            const double q = quant(df);
            return cdf(shift - q, df) + (type == "two-sided" ? cdf(-shift - q, df) : 0.0);
        };
        auto power_at = [&](double n, int samples) {
            if (samples == 1) return power_for(effect * std::sqrt(n), n - 1.0);
            const auto [n1, n2] = setup.sizes(n);
            return power_for(effect * std::sqrt(n1 * (n2 / (n1 + n2))), n1 + n2 - 2.0);
        };
        auto ci_ok = [&](double n) { return quant(n - 1.0) / std::sqrt(n) <= effect; };
        const bool user = !std::isnan(given);
        const double n_ci = user ? given : smallest(ci_ok);
        const double n_1 = user ? given : smallest([&](double n) { return power_at(n, 1) >= power; });
        const double n_2 = user ? given : smallest([&](double n) { return power_at(n, 2) >= power; });
        if (std::isnan(n_ci) || std::isnan(n_1) || std::isnan(n_2)) {
            return bad("The shift is too small relative to sigma: more than 1e12 observations would be needed.");
        }
        const auto n_1sam = static_cast<std::int64_t>(n_1);
        const auto [n2_first, n2_second] = setup.sizes(n_2);
        const auto n_2sam = static_cast<std::int64_t>(n2_first);
        const bool unequal = n2_first != n2_second;
        const std::string test = use_z ? "Z-Test (" : "t-Test (";

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Required Sample Sizes";
        tbl.headers = {"Design", "Required n (per group)", "Achieved Power"};
        tbl.rows = {
            {type == "two-sided" ? "Mean CI Half-Width (+/- delta)" : "Mean Confidence Bound (delta)", static_cast<std::int64_t>(n_ci), std::monostate{}},
            {"One-Sample " + test + type + ")", n_1sam, power_at(n_1, 1)},
            {"Two-Sample " + test + type + (unequal ? ")" : ", per group)"), n_2sam, power_at(n_2, 2)}
        };
        if (unequal) {
            tbl.headers = {"Design", "Required n (first sample)", "Achieved Power", "n of the Second Sample"};
            for (auto& row : tbl.rows) row.push_back(std::monostate{});
            tbl.rows.back().back() = static_cast<std::int64_t>(n2_second);
        }
        const double half_width = quant(n_ci - 1.0) / std::sqrt(n_ci) * sigma;
        if (user) {
            tbl.title = "Results for the Given Sample Size";
            tbl.headers[1] = unequal ? "n (first sample)" : "n (per group)";
            tbl.footnotes.push_back("Largest error of the mean (distance of the confidence limits) with n = " + fmt_num(given, 10) + ": " + fmt_num(half_width, 6));
        }

        PlotSpec p;
        p.key = "power_curve";
        p.title = "Power vs Sample Size (delta=" + fmt_num(delta, 4) + ", sigma=" + fmt_num(sigma, 4) + ")";
        p.kind = PlotKind::Line;
        p.x_label = "Sample Size (n)";
        p.y_label = "Power";
        PlotSeries s;
        s.name = "Power (1-sample)";
        s.kind = PlotKind::Line;
        s.show_line = true;
        const double nmax = std::max(20.0, 2.0 * n_1);
        double last = 0.0;
        for (int i = 0; i <= 40; ++i) {
            const double n = std::round(2.0 + (nmax - 2.0) * i / 40.0);
            if (n == last) continue;
            last = n;
            s.x.push_back(n);
            s.y.push_back(std::clamp(power_at(n, 1), 0.0, 1.0));
        }
        p.series.push_back(std::move(s));
        if (!user) p.ref_lines.push_back({true, power, "Target Power", "#DC2626", "dash"});

        // The plot of the reference documentation: power against the true mean for the sample size found above.
        const double null = req.option_double("null_value", 0.0);
        const double side = lower ? -1.0 : 1.0;
        const double reach = quant(n_1 - 1.0) / std::sqrt(n_1) * sigma;
        PlotSpec curve;
        curve.key = "mean_curve";
        curve.title = "Power Curve for One Mean (alpha = " + fmt_num(100.0 * alpha, 4) + "%, n = " + fmt_num(n_1, 10) + ")";
        curve.kind = PlotKind::Line;
        curve.x_label = "True Mean (null hypothesis = " + fmt_num(null) + ")";
        curve.y_label = "Power";
        PlotSeries c;
        c.name = "Power";
        c.kind = PlotKind::Line;
        c.show_line = true;
        c.show_markers = false;
        for (int i = -100; i <= 100; ++i) {
            const double d = 2.0 * std::max(delta, reach) * i / 100.0;
            c.x.push_back(null + d);
            c.y.push_back(std::clamp(power_for(side * d / sigma * std::sqrt(n_1), n_1 - 1.0), 0.0, 1.0));
        }
        curve.series.push_back(std::move(c));
        curve.ref_lines.push_back({false, null + side * delta, "Alternative", "#DC2626", "solid"});
        if (type == "two-sided" || lower) curve.ref_lines.push_back({false, null - reach, "Lower limit", "#C026D3", "dash"});
        if (type == "two-sided" || !lower) curve.ref_lines.push_back({false, null + reach, "Upper limit", "#C026D3", "dash"});

        ProcedureOutput out;
        out.procedure_id = "STATLETSAMSIZE";
        out.title = "Sample Size Determination";
        out.scalars["n_ci"] = n_ci;
        out.scalars["n_one_sample"] = n_1;
        out.scalars["n_two_sample"] = n_2;
        out.scalars["power_one_sample"] = power_at(n_1, 1);
        out.scalars["power_two_sample"] = power_at(n_2, 2);
        out.scalars["n_first"] = n2_first;
        out.scalars["n_second"] = n2_second;
        out.scalars["error_limit"] = half_width;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.plots.push_back(std::move(curve));
        if (user) {
            out.analysis_summary = "With n=" + fmt_num(given, 10) + " the power against delta=" + fmt_num(delta, 4) + " is " + fmt_num(power_at(n_1, 1), 4) +
                                   " (1-sample) or " + fmt_num(power_at(n_2, 2), 4) + " (2-sample" +
                                   (unequal ? ", second sample " + fmt_num(n2_second, 10) : std::string()) + ").";
            return out;
        }
        out.analysis_summary = "To detect delta=" + fmt_num(delta, 4) + " with sigma=" + fmt_num(sigma, 4) +
                               " at alpha=" + fmt_num(alpha, 3) + ", power=" + fmt_num(power, 3) +
                               ": n=" + std::to_string(n_1sam) + " (1-sample) or " + std::to_string(n_2sam) +
                               (unequal ? " and " + fmt_num(n2_second, 10) + " (2-sample)." : "/group (2-sample).");
        return out;
    }

private:
    struct Setup {
        double sigma, delta, alpha, power;
        bool two_sided, lower;
        double given;  // sample size entered by the user, or NaN
        double first;  // share of the first of two samples

        // Sizes of two samples: n is the smaller one while searching, the first one when it is given.
        [[nodiscard]] std::pair<double, double> sizes(double n) const {
            if (!std::isnan(given)) return {n, std::max(2.0, std::round(n * ((1.0 - first) / first)))};
            const double other = std::ceil(n * (std::max(first, 1.0 - first) / std::min(first, 1.0 - first)) - 1e-9);
            return first <= 0.5 ? std::pair{n, other} : std::pair{other, n};
        }
    };

    // Smallest n >= 2 meeting a monotone condition; NaN above 1e12.
    template <class Ok>
    static double smallest(Ok&& ok) {
        constexpr double kMaxN = 1e12;
        double hi = 2.0;
        while (hi <= kMaxN && !ok(hi)) hi *= 2.0;
        if (hi > kMaxN) return kNaN;
        double lo = 0.5 * hi;
        while (hi - lo > 1.0) {
            const double mid = std::floor(0.5 * (lo + hi));
            (ok(mid) ? hi : lo) = mid;
        }
        return hi;
    }

    // P(Q <= q) for the studentized range of k means with df degrees of freedom (Simpson's rule twice).
    static double studentized_range_cdf(double q, int k, double df) {
        auto simpson = [](double a, double b, int m, auto&& g) {
            double sum = g(a) + g(b);
            for (int i = 1; i < m; ++i) sum += (i % 2 ? 4.0 : 2.0) * g(a + (b - a) * i / m);
            return sum * (b - a) / (3.0 * m);
        };
        const double logc = std::log(2.0) + 0.5 * df * std::log(0.5 * df) - std::lgamma(0.5 * df);
        const double lo = std::sqrt(st::math::chi2_quantile(1e-12, df) / df);
        const double hi = std::sqrt(st::math::chi2_quantile(1.0 - 1e-12, df) / df);
        return simpson(lo, hi, 80, [&](double s) {
            if (s <= 0.0) return 0.0;
            const double range = simpson(-8.0, 8.0, 160, [&](double z) {
                const double inside = 0.5 * (std::erfc(-z / std::sqrt(2.0)) - std::erfc(-(z - q * s) / std::sqrt(2.0)));
                return std::exp(-0.5 * z * z) / std::sqrt(2.0 * kPi) * std::pow(std::max(inside, 0.0), k - 1);
            });
            return std::exp(logc + (df - 1.0) * std::log(s) - 0.5 * df * s * s) * k * range;
        });
    }
    static constexpr double kPi = 3.14159265358979323846;

    // Exact test for a count with mean n * p0: reject in the tails holding at most `tail` each.
    struct CountTest {
        bool binomial;
        double p0, tail;
        double low{-1.0}, high{0.0};  // reject when X <= low or X >= high

        double cdf(double k, double n, double p) const {
            if (k < 0.0) return 0.0;
            if (binomial) return k >= n ? 1.0 : st::math::binomial_cdf(k, n, p);
            return st::math::poisson_cdf(k, n * p);
        }
        // Last k in [from, ...) with ok(k), where ok is true up to some point and ok(from) holds.
        template <class Ok>
        static double last_true(double from, Ok&& ok) {
            double step = 1.0;
            while (ok(from + step)) {
                from += step;
                step *= 2.0;
            }
            while (step > 1.0) {
                step *= 0.5;
                if (ok(from + step)) from += step;
            }
            return from;
        }
        // The limits never decrease with n, so a scan over increasing n starts from the previous ones.
        void set_n(double n) {
            low = last_true(low, [&](double k) { return k < 0.0 || cdf(k, n, p0) <= tail; });
            // high - 1 is the last value that is not rejected
            high = 1.0 + last_true(std::max(high - 1.0, -1.0), [&](double k) { return k < 0.0 || 1.0 - cdf(k - 1.0, n, p0) > tail; });
        }
        double power(double n, double p, bool use_low, bool use_high) const {
            return (use_low ? cdf(low, n, p) : 0.0) + (use_high ? 1.0 - cdf(high - 1.0, n, p) : 0.0);
        }
    };

    static st::core::Result<ProcedureOutput> other_parameter(const std::string& parameter, const ProcedureRequest& req,
                                                             st::core::JobContext& job, const Setup& in) {
        using Fn = std::function<double(double, double)>;
        auto bad = [](const std::string& msg) { return st::core::make_error(st::core::ErrorCode::InvalidArgument, msg); };
        const std::string goal = to_lower_ascii(req.option_str("goal", "power"));
        const bool user = goal == "user input n";
        if (goal != "power" && goal != "absolute error" && goal != "relative error" && !user) return bad("Unknown goal: " + goal);
        const bool two_samples = parameter == "sigma ratio" || parameter == "two proportions" || parameter == "two rates";
        const double tail = in.two_sided ? 0.5 * in.alpha : in.alpha;
        const double z = -st::math::normal_quantile(tail);
        const double null = req.option_double("null_value", kNaN);
        const bool capability = parameter == "cp" || parameter == "cpk" || parameter == "cpm";
        const double delta = in.delta;
        auto phi = [](double x) { return st::math::normal_cdf(x); };

        std::string label, unit = "observations", note;
        double centre = null;     // true value under the null hypothesis; the error is relative to it
        double lowest = -std::numeric_limits<double>::infinity(), highest = -lowest;  // range of the parameter
        Fn power;                 // (n, signed difference); near tail only, as in the documentation
        std::function<double(double)> below, above;  // distances from the estimate to the confidence limits
        bool exact = false;

        if (parameter == "sigma") {
            label = "Normal sigma";
            centre = in.sigma;
            lowest = 0.0;
            power = [=, s = in.sigma](double n, double d) {
                const double l = d > 0.0 ? s / (s + d) : (s + d) / s;
                return phi((1.0 - l) * std::sqrt(std::max(0.0, 2.0 * (n - 1.5))) - l * z);
            };
            below = [=, s = in.sigma](double n) { return s * (1.0 - std::sqrt((n - 1.0) / st::math::chi2_quantile(1.0 - tail, n - 1.0))); };
            above = [=, s = in.sigma](double n) { return s * (std::sqrt((n - 1.0) / st::math::chi2_quantile(tail, n - 1.0)) - 1.0); };
            note = "Power by the normal approximation of the reference documentation.";
        } else if (parameter == "proportion") {
            if (!(null > 0.0 && null < 1.0)) return bad("Enter the null hypothesis: a proportion between 0 and 1.");
            label = "Binomial proportion";
            lowest = 0.0;
            highest = 1.0;
            exact = true;
            below = [=](double n) { return null - st::math::beta_quantile(tail, n * null, n * (1.0 - null) + 1.0); };
            above = [=](double n) { return st::math::beta_quantile(1.0 - tail, n * null + 1.0, n * (1.0 - null)) - null; };
            note = "Exact binomial probabilities. The power is not monotone in n; this is the smallest n that reaches the target.";
        } else if (parameter == "rate") {
            if (!(null > 0.0) || !std::isfinite(null)) return bad("Enter the null hypothesis: a positive rate.");
            label = "Poisson rate";
            lowest = 0.0;
            exact = true;
            below = [=](double n) { return null - st::math::chi2_quantile(tail, 2.0 * n * null) / (2.0 * n); };
            above = [=](double n) { return st::math::chi2_quantile(1.0 - tail, 2.0 * (n * null + 1.0)) / (2.0 * n) - null; };
            note = "Exact Poisson probabilities. The power is not monotone in n; this is the smallest n that reaches the target.";
        } else if (parameter == "sigma ratio") {
            centre = std::isnan(null) ? 1.0 : null;
            if (!(centre > 0.0) || !std::isfinite(centre)) return bad("The ratio of the standard deviations must be positive.");
            label = "Ratio of two normal sigmas";
            unit = "observations per sample";
            lowest = 0.0;
            power = [=](double n, double d) {
                const auto [n1, n2] = in.sizes(n);
                // The documentation solves for the second sample above and for the first one below the null hypothesis.
                const double size = d > 0.0 ? 2.0 * (n2 - 1.0) * (n1 / (n1 + n2)) : 2.0 * (n1 - 1.0) * (n2 / (n1 + n2));
                return phi(std::abs(std::log1p(d / centre)) * std::sqrt(size) - z);
            };
            above = [=](double n) {
                const auto [n1, n2] = in.sizes(n);
                return centre * (std::sqrt(st::math::f_quantile(1.0 - tail, n2 - 1.0, n1 - 1.0)) - 1.0);
            };
            below = [=](double n) {
                const auto [n1, n2] = in.sizes(n);
                return centre * (1.0 - 1.0 / std::sqrt(st::math::f_quantile(1.0 - tail, n1 - 1.0, n2 - 1.0)));
            };
        } else if (parameter == "two proportions" || parameter == "two rates") {
            const bool prop = parameter == "two proportions";
            if (!(null > 0.0) || !std::isfinite(null) || (prop && null >= 1.0)) {
                return bad(prop ? "Enter the common proportion (between 0 and 1) as the assumed value." : "Enter the common rate (positive) as the assumed value.");
            }
            label = prop ? "Difference of two proportions" : "Difference of two Poisson rates";
            unit = "observations per sample";
            centre = 0.0;
            highest = prop ? 2.0 * std::min(null, 1.0 - null) : null;
            lowest = -highest;
            power = [=](double n, double d) {
                const double a = std::abs(d);
                const double s = prop ? 2.0 * (std::asin(std::sqrt(null + 0.5 * a)) - std::asin(std::sqrt(null - 0.5 * a)))
                                      : a / std::pow((null + a) * (null - a), 0.25);
                const auto [n1, n2] = in.sizes(n);
                return phi(s * std::sqrt(n1 * (n2 / (n1 + n2))) - z);
            };
            below = above = [=](double n) {
                const auto [n1, n2] = in.sizes(n);
                return z * std::sqrt((prop ? null * (1.0 - null) : null) * (1.0 / n1 + 1.0 / n2));
            };
        } else if (parameter == "several means") {
            const auto k_r = bounded_int(req, "samples", 3, 3, 200);
            if (!k_r) return k_r.error();
            const int k = *k_r;
            label = "Largest difference between " + std::to_string(k) + " normal means";
            unit = "observations per sample";
            centre = 0.0;
            power = [=, s = in.sigma, alpha = in.alpha](double n, double d) {
                const double df1 = k - 1.0, df2 = k * (n - 1.0), nc = n * d * d / (2.0 * s * s);
                const double crit = st::math::f_quantile(1.0 - alpha, df1, df2);
                if (nc <= 0.0) return alpha;
                using Policy = boost::math::policies::policy<boost::math::policies::overflow_error<boost::math::policies::ignore_error>>;
                const boost::math::non_central_f_distribution<double, Policy> dist(df1, df2, nc);
                return boost::math::cdf(boost::math::complement(dist, crit));
            };
            below = above = [=, s = in.sigma](double n) {  // quantile of the studentized range * s / sqrt(n)
                const double df = k * (n - 1.0);
                double lo = 0.0, hi = 1.0;
                while (studentized_range_cdf(hi, k, df) < 1.0 - in.alpha && hi < 1e4) hi *= 2.0;
                for (int i = 0; i < 40; ++i) {
                    const double mid = 0.5 * (lo + hi);
                    (studentized_range_cdf(mid, k, df) < 1.0 - in.alpha ? lo : hi) = mid;
                }
                return hi * s / std::sqrt(n);
            };
            note = "Power of the ANOVA F test; error limits by Tukey's method. Always two-sided.";
        } else if (parameter == "correlation") {
            if (!(std::abs(null) < 1.0)) return bad("Enter the null hypothesis: a correlation between -1 and 1.");
            label = "Pearson correlation";
            lowest = -1.0;
            highest = 1.0;
            const double z0 = std::atanh(null);
            power = [=](double n, double d) {
                if (n < 4.0) return 0.0;
                if (null == 0.0) {
                    const double shift = std::abs(d) * std::sqrt((n - 2.0) / (1.0 - d * d));
                    return st::math::t_cdf(shift + st::math::t_quantile(tail, n - 2.0), n - 2.0);
                }
                return phi(std::abs(std::atanh(null + d) - z0) * std::sqrt(n - 3.0) - z);
            };
            below = [=](double n) { return n < 4.0 ? 2.0 : null - std::tanh(z0 - z / std::sqrt(n - 3.0)); };
            above = [=](double n) { return n < 4.0 ? 2.0 : std::tanh(z0 + z / std::sqrt(n - 3.0)) - null; };
        } else if (capability) {
            label = parameter == "cp" ? "Capability index Cp" : (parameter == "cpk" ? "Capability index Cpk" : "Capability index Cpm");
            centre = 1.0;
            const double z1 = -st::math::normal_quantile(in.alpha);
            const double shift = req.option_double("shift", 0.0);
            if (parameter == "cpk" && (!(null > 0.0) || !std::isfinite(null))) return bad("Enter the estimated Cpk (positive) as the assumed value.");
            if (!(shift >= 0.0) || !std::isfinite(shift)) return bad("The shift must not be negative.");
            below = [=, alpha = in.alpha](double n) {
                if (parameter == "cp") return 1.0 - std::sqrt(st::math::chi2_quantile(alpha, n - 1.0) / (n - 1.0));
                if (parameter == "cpk") return z1 * std::sqrt(1.0 / (9.0 * n) + null * null / (2.0 * (n - 1.0))) / null;
                const double l = n * shift * shift, f = (n + l) * (n + l) / (n + 2.0 * l);
                return 1.0 - std::sqrt(n * st::math::chi2_quantile(alpha, f) / ((n - 1.0) * f));
            };
            note = "Largest relative distance of the lower confidence bound (level 1 - alpha) below the estimated index.";
        } else {
            return bad("Unknown parameter: " + parameter);
        }

        // Directions that count: both for a two-sided test, as far as the parameter allows them.
        const bool by_power = (goal == "power" || user) && !capability;
        const bool symmetric = parameter == "several means";
        bool down = in.two_sided || in.lower, up = in.two_sided || !in.lower;
        if (symmetric) down = false, up = true;
        double n = kNaN, reached = kNaN, target = in.power;
        CountTest count{parameter == "proportion", exact ? null : 0.5, tail};
        if (by_power) {
            const bool can_down = centre - delta > lowest, can_up = centre + delta < highest;
            const bool reachable = (down && can_down) || (up && can_up);
            if (!reachable && !user) {
                return bad("The difference to detect is too large: the alternative lies outside the range of the parameter.");
            }
            const bool use_down = down && can_down, use_up = up && can_up;
            if (down != use_down || up != use_up) note += std::string(note.empty() ? "" : " ") + "Only one side of the null hypothesis can be reached by this difference.";
            auto worst = [&](double m) {
                double w = 1.0;
                if (exact) {
                    if (use_down) w = std::min(w, count.power(m, centre - delta, down, up));
                    if (use_up) w = std::min(w, count.power(m, centre + delta, down, up));
                } else {
                    if (use_down) w = std::min(w, power(m, -delta));
                    if (use_up) w = std::min(w, power(m, delta));
                }
                return w;
            };
            if (user) {
                n = in.given;
                if (exact) count.set_n(n);
            } else if (exact) {
                constexpr double kMaxScan = 100000.0;
                // Normal approximation: refuses hopeless requests at once and skips the first half of long scans.
                const double var = count.binomial ? null * (1.0 - null) : null;
                const double about = var * std::pow((z - st::math::normal_quantile(1.0 - target)) / delta, 2);
                const double first = about * var > 2000.0 ? std::floor(0.5 * about) : 1.0;
                for (double m = first; m <= kMaxScan && about < 2.0 * kMaxScan; ++m) {
                    if (static_cast<long long>(m) % 256 == 0) job.throw_if_cancelled();
                    count.set_n(m);
                    if (worst(m) >= target) {
                        n = m;
                        break;
                    }
                }
                if (std::isnan(n)) return bad("More than 100,000 observations would be needed for the exact test.");
            } else {
                n = smallest([&](double m) { return worst(m) >= target; });
            }
            if (!std::isnan(n) && reachable) reached = worst(n);
        } else {
            const double rel = req.option_double("relative_error", 10.0);
            if (goal == "relative error" || capability) {
                if (!(rel > 0.0 && rel < 100.0)) return bad("The relative error must be between 0 and 100 percent.");
                if (centre == 0.0) return bad("A relative error needs a parameter value other than 0.");
                target = 0.01 * rel * std::abs(centre);
            } else {
                target = delta;
            }
            if (capability) down = true, up = false;
            auto worst = [&](double m) { return std::max(down ? below(m) : 0.0, up ? above(m) : 0.0); };
            n = user ? in.given : smallest([&](double m) {
                job.throw_if_cancelled();
                return worst(m) <= target;
            });
            if (!std::isnan(n)) reached = worst(n);
        }
        if (std::isnan(n)) return bad("More than 1e12 observations would be needed.");

        ProcedureOutput out;
        out.procedure_id = "STATLETSAMSIZE";
        out.title = "Sample Size Determination: " + label;
        out.scalars["n"] = n;
        if (!std::isnan(reached)) out.scalars[by_power ? "achieved_power" : "achieved_error"] = reached;
        const auto [n1, n2] = two_samples ? in.sizes(n) : std::pair{n, n};
        const bool unequal = n1 != n2;
        TableOutput tbl;
        tbl.key = "table";
        tbl.title = user ? "Results for the Given Sample Size" : "Required Sample Size";
        tbl.headers = {"Item", "Value"};
        const std::string item = user ? "Given n" : "Required n";
        if (unequal) {
            tbl.rows = {{"Parameter", label}, {item + " (first sample)", static_cast<std::int64_t>(n1)},
                        {std::string(user ? "Size" : "Required n") + " (second sample)", static_cast<std::int64_t>(n2)}};
        } else {
            tbl.rows = {{"Parameter", label}, {item + " (" + unit + ")", static_cast<std::int64_t>(n)}};
        }
        if (two_samples) {
            out.scalars["n_first"] = n1;
            out.scalars["n_second"] = n2;
        }
        if (!user) tbl.rows.push_back({by_power ? "Target power" : (capability ? "Largest relative error" : "Largest error"), target});
        tbl.rows.push_back({by_power ? (user ? "Power at the alternative" : "Achieved power") : "Achieved error", std::isnan(reached) ? CellValue{} : CellValue{reached}});
        tbl.rows.push_back({"Alpha", in.alpha});
        // Confidence limits when the estimate equals the null hypothesis
        std::vector<ReferenceLine> limits;
        if (!capability && !(parameter == "correlation" && n < 4.0)) {
            const auto add_limit = [&](bool on, double value, const char* name, const char* key) {
                if (!on || !std::isfinite(value)) return;
                limits.push_back({false, value, name, "#C026D3", "dash"});
                tbl.rows.push_back({std::string(name) + " around the null value", value});
                out.scalars[key] = value;
            };
            add_limit(down, centre - below(n), "Lower limit", "lower_limit");
            add_limit(up, centre + above(n), "Upper limit", "upper_limit");
        }
        if (!note.empty()) tbl.footnotes.push_back(note);
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "power_curve";
        p.kind = PlotKind::Line;
        PlotSeries s;
        s.kind = PlotKind::Line;
        s.show_line = true;
        if (by_power) {
            s.show_markers = false;
            p.title = "Power Curve (n = " + (unequal ? fmt_num(n1, 10) + " and " + fmt_num(n2, 10) : fmt_num(n, 10)) + ")";
            p.x_label = "True " + label;
            p.y_label = "Power";
            s.name = "Power";
            for (int i = -60; i <= 60; ++i) {
                const double d = 2.0 * delta * i / 60.0;
                if (!(centre + d > lowest && centre + d < highest)) continue;
                double v = 0.0;
                if (exact) {
                    v = count.power(n, centre + d, down, up);
                } else if (symmetric) {
                    if (d < 0.0) continue;
                    v = power(n, d);
                } else if (i == 0) {
                    v = in.alpha;
                } else {
                    // The documentation's formulas cover the tail on the side of the difference.
                    if (d < 0.0 ? !down : !up) continue;
                    v = std::max(power(n, d), in.two_sided ? in.alpha : 0.0);
                }
                s.x.push_back(centre + d);
                s.y.push_back(std::clamp(v, 0.0, 1.0));
            }
            if (!user) p.ref_lines.push_back({true, target, "Target Power", "#DC2626", "dash"});
            if (const double alt = centre + (up ? delta : -delta); alt > lowest && alt < highest) {
                p.ref_lines.push_back({false, alt, "Alternative", "#DC2626", "solid"});
            }
            p.ref_lines.insert(p.ref_lines.end(), limits.begin(), limits.end());
        } else {
            p.title = label + ": error against sample size";
            p.x_label = unequal ? "Size of the Smaller Sample" : "Sample Size (n)";
            p.y_label = capability ? "Relative Error" : "Error";
            s.name = "Error";
            double last = 0.0;
            const int points = symmetric ? 15 : 40;
            for (int i = 0; i <= points; ++i) {
                const double from = std::max(4.0, std::ceil(0.25 * n));
                const double m = std::round(from + (std::max(2.0 * n, 20.0) - from) * i / points);
                if (m == last) continue;
                last = m;
                s.x.push_back(m);
                s.y.push_back(std::max(down ? below(m) : 0.0, up ? above(m) : 0.0));
            }
            if (!user) p.ref_lines.push_back({true, target, "Target", "#DC2626", "dash"});
        }
        p.series.push_back(std::move(s));
        out.plots.push_back(std::move(p));
        const std::string sizes = unequal ? "n1 = " + fmt_num(n1, 10) + " and n2 = " + fmt_num(n2, 10) : "n = " + fmt_num(n, 10) + " " + unit;
        out.analysis_summary = label + ": " + sizes + (user ? "" : " needed") +
                               (std::isnan(reached) ? "." : std::string(" (") + (by_power ? "power " : "error ") + fmt_num(reached, 4) + ").");
        return out;
    }
};

// ============================================================================
// 11. STATLETSMOOTHING — Exponential Smoothing Statlet
// ============================================================================
class StatletSmoothingProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETSMOOTHING", "Exponential Smoothing Statlet", "Statlets/Time Series/Exponential Smoothing", "Statlets",
                         "Simple exponential smoothing with optimal or user-defined smoothing constant alpha.",
                         {"statlet", "smoothing", "timeseries", "ses"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Time Series", InputKind::NumericColumn, true, "Observed series", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {{"alpha", "Alpha (0 = optimize)", OptionKind::Double, 0.0, 0.0, 0.99, true, {}, "Smoothing constant"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Smoothing Summary", OutputKind::Table, true, {}},
            {"plot", "Smoothed Series", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "Y", "Series"}));
        if (!col) return col.error();
        if (col->values.size() < 4) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=4 observations.");
        const double a = req.option_double("alpha", 0.0);
        if (!(a >= 0.0 && a < 1.0)) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Alpha must be at least 0 and below 1.");
        const auto ses = st::math::simple_exp_smoothing(col->values, a);

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Simple Exponential Smoothing Results";
        tbl.headers = {"Metric", "Value"};
        tbl.rows = {
            {"Observations", static_cast<std::int64_t>(col->values.size())},
            {"Alpha", ses.alpha}, {"Final Level (Forecast)", ses.level},
            {"SSE", ses.sse}, {"MSE", ses.mse}, {"RMSE", ses.rmse}
        };

        PlotSpec p;
        p.key = "plot";
        p.title = "Exponential Smoothing: " + col->name + " (alpha=" + fmt_num(ses.alpha, 3) + ")";
        p.kind = PlotKind::Line;
        p.x_label = "Time";
        p.y_label = col->name;
        PlotSeries obs, fit;
        obs.name = "Observed"; obs.kind = PlotKind::Line; obs.show_line = true; obs.color = palette_color(0);
        fit.name = "Smoothed"; fit.kind = PlotKind::Line; fit.show_line = true; fit.show_markers = false; fit.color = "#DC2626";
        for (std::size_t i = 0; i < col->values.size(); ++i) {
            obs.x.push_back(static_cast<double>(i + 1));
            obs.y.push_back(col->values[i]);
            if (i < ses.fitted.size() && std::isfinite(ses.fitted[i])) {
                fit.x.push_back(static_cast<double>(i + 1));
                fit.y.push_back(ses.fitted[i]);
            }
        }
        p.series.push_back(std::move(obs));
        p.series.push_back(std::move(fit));

        ProcedureOutput out;
        out.procedure_id = "STATLETSMOOTHING";
        if (col->missing_count > 0) {
            out.warnings.push_back(std::to_string(col->missing_count) + " missing value(s) skipped; the series was closed up over the gaps.");
        }
        out.title = p.title;
        out.scalars["alpha"] = ses.alpha;
        out.scalars["rmse"] = ses.rmse;
        out.scalars["forecast"] = ses.level;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Simple exponential smoothing for " + col->name + ": alpha=" + fmt_num(ses.alpha, 3) +
                               ", RMSE=" + fmt_num(ses.rmse, 4) + ", next forecast=" + fmt_num(ses.level, 4) + ".";
        return out;
    }
};

// ============================================================================
// 12. STATLETSPIRAL — Spiral Plot Statlet
// ============================================================================
class StatletSpiralProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETSPIRAL", "Spiral Plot Statlet", "Statlets/Time Series/Spiral Plot", "Statlets",
                         "Maps a periodic time series onto an Archimedean spiral to reveal seasonal and secular patterns.",
                         {"statlet", "spiral", "seasonal", "timeseries"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Time Series", InputKind::NumericColumn, true, "Periodic series", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {{"period", "Cycle Length", OptionKind::Int, 12, 2, 366, true, {}, "Samples per full revolution"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Spiral Summary", OutputKind::Table, true, {}},
            {"plot", "Spiral Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "Y", "Series"}));
        if (!col) return col.error();
        if (col->values.size() < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=3 points.");
        const auto period_r = bounded_int(req, "period", 12, 2, 366);
        if (!period_r) return period_r.error();
        const int period = *period_r;
        const auto s = st::math::compute_summary_stats(col->values);
        const double span = s.range > 0.0 ? s.range : 1.0;

        PlotSpec p;
        p.key = "plot";
        p.title = "Spiral Plot: " + col->name + " (period=" + std::to_string(period) + ")";
        p.kind = PlotKind::Polar;
        PlotSeries ser;
        ser.name = col->name;
        ser.kind = PlotKind::Polar;
        ser.show_line = true;
        for (std::size_t i = 0; i < col->values.size(); ++i) {
            // Position follows the datasheet row, so a missing value leaves a gap instead of shifting the season.
            const double rev = static_cast<double>(col->row_indices[i] - col->row_indices.front()) / static_cast<double>(period);
            const double angle = 2.0 * kPi * rev;
            const double r = 1.0 + rev + 0.35 * (col->values[i] - s.minimum) / span;
            ser.x.push_back(r * std::cos(angle));
            ser.y.push_back(r * std::sin(angle));
            ser.z.push_back(col->values[i]);
        }
        p.series.push_back(std::move(ser));

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Spiral Summary";
        tbl.headers = {"Metric", "Value"};
        tbl.rows = {
            {"Observations", static_cast<std::int64_t>(col->values.size())},
            {"Cycle Length", static_cast<std::int64_t>(period)},
            {"Revolutions", static_cast<double>(col->row_indices.back() - col->row_indices.front() + 1) / static_cast<double>(period)},
            {"Mean", s.mean}, {"Std. Dev.", s.stddev}
        };

        ProcedureOutput out;
        out.procedure_id = "STATLETSPIRAL";
        note_dropped(out, col->missing_count);
        out.title = p.title;
        out.scalars["period"] = static_cast<double>(period);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Spiral plot of " + col->name + " across " + std::to_string(col->values.size()) + " observations.";
        return out;
    }
};

// ============================================================================
// 13. STATLETSURFACE — Surface-Fitting Statlet (Polynomial RSM)
// ============================================================================
class StatletSurfaceProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETSURFACE", "Surface-Fitting Statlet", "Statlets/Regression/Surface-Fitting", "Statlets",
                         "Fits Z^p on X^q1 and Y^q2 (power 0 = log) by least squares, optionally with an interaction or full quadratic terms.",
                         {"statlet", "surface", "rsm", "quadratic"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, true, "X predictor", {}},
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Y predictor", {}},
            {"Z", "Z Response", InputKind::NumericColumn, true, "Response", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"model", "Model", OptionKind::Enum, "linear", 0, 0, false, {"linear", "interaction", "quadratic"}, "Terms in the model"},
            {"x_power", "X Power", OptionKind::Double, 1.0, -5.0, 5.0, true, {}, "0 = logarithm"},
            {"y_power", "Y Power", OptionKind::Double, 1.0, -5.0, 5.0, true, {}, "0 = logarithm"},
            {"z_power", "Z Power", OptionKind::Double, 1.0, -5.0, 5.0, true, {}, "0 = logarithm"},
            {"lowess", "Add LOWESS Smooth", OptionKind::Bool, false, 0, 0, false, {}, "Locally weighted linear regression, shown next to the fitted surface"},
            {"window", "LOWESS Window (%)", OptionKind::Double, 50.0, 5.0, 100.0, true, {}, "Nearest neighbours used at each position, in percent of the data"},
            {"optimize", "Optimize Powers", OptionKind::Enum, "none", 0, 0, false, {"none", "predictors", "response", "all"},
             "Search powers between -5 and 5 (positive data only): predictors X and Y by least squares, response Z by the Box-Cox method; replaces the powers above"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coeffs", "Surface Model Coefficients", OutputKind::Table, true, {}},
            {"powers", "Optimal Powers", OutputKind::Table, false, {}},
            {"plot", "Fitted Surface", OutputKind::Plot, true, {}},
            {"lowess", "LOWESS Smooth", OutputKind::Plot, false, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y"}), pick_input(req, {"Z", "Data"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        const std::string model = to_lower_ascii(req.option_str("model", "linear"));
        const int terms = model == "linear" ? 3 : (model == "interaction" ? 4 : (model == "quadratic" ? 6 : 0));
        if (terms == 0) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Unknown model: " + model);
        if (n <= static_cast<std::size_t>(terms)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "This model needs at least " + std::to_string(terms + 1) + " complete rows.");
        }
        std::array<double, 3> powers = {req.option_double("x_power", 1.0), req.option_double("y_power", 1.0), req.option_double("z_power", 1.0)};
        const std::string optimize = to_lower_ascii(req.option_str("optimize", "none"));
        std::vector<std::string> power_warnings;
        std::optional<TableOutput> power_table;
        if (optimize != "none") {
            const auto found = optimal_powers(*mn, terms, powers, optimize, power_warnings, job);
            if (!found) return found.error();
            powers = *found;
            power_table.emplace();
            power_table->key = "powers";
            power_table->title = "Optimal Powers";
            power_table->headers = {"Variable", "Role", "Power"};
            for (std::size_t k = 0; k < 3; ++k) power_table->rows.push_back({mn->names[k], std::string(k == 2 ? "response" : "predictor"), powers[k]});
            power_table->footnotes.push_back("Power 0 is the logarithm. The powers minimize the mean squared error of the Box-Cox transformed response.");
        }
        const auto [q1, q2, pz] = powers;
        const auto power = [](double v, double q) { return q == 1.0 ? v : (q == 0.0 ? std::log(v) : std::pow(v, q)); };
        auto design = [&](double xv, double yv) {
            const double a = power(xv, q1), b = power(yv, q2);
            Eigen::RowVectorXd row(terms);
            row(0) = 1.0;
            row(1) = a;
            row(2) = b;
            if (terms == 4) row(3) = a * b;
            if (terms == 6) {
                row(3) = a * a;
                row(4) = b * b;
                row(5) = a * b;
            }
            return row;
        };

        Eigen::MatrixXd X(static_cast<Eigen::Index>(n), terms);
        Eigen::VectorXd vy(static_cast<Eigen::Index>(n));
        for (std::size_t i = 0; i < n; ++i) {
            X.row(static_cast<Eigen::Index>(i)) = design(mn->cols[0][i], mn->cols[1][i]);
            vy(static_cast<Eigen::Index>(i)) = power(mn->cols[2][i], pz);
        }
        if (!X.allFinite() || !vy.allFinite()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "These powers cannot be applied: a log or fractional power needs positive data.");
        }
        Eigen::MatrixXd scaled = X;
        for (int j = 0; j < terms; ++j) {
            const double len = scaled.col(j).norm();
            if (len > 0.0) scaled.col(j) /= len;
        }
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(scaled);
        qr.setThreshold(1e-10);
        if (qr.rank() < terms) {
            return st::core::make_error(st::core::ErrorCode::SingularMatrix,
                                        "The model terms are linearly dependent (X or Y constant, collinear, or too few distinct values).");
        }
        auto ols = st::math::fit_ols(X, vy, true);
        if (!ols) return ols.error();

        const std::string nx = power_label("X", q1), ny = power_label("Y", q2);
        std::vector<std::string> term_names = {"Intercept", nx, ny};
        if (terms == 4) term_names.push_back(nx + "*" + ny);
        if (terms == 6) term_names.insert(term_names.end(), {nx + "^2", ny + "^2", nx + "*" + ny});
        TableOutput tbl;
        tbl.key = "coeffs";
        tbl.title = "Surface Fit (" + model + ", R^2 = " + fmt_num(ols->r_squared, 4) + ")";
        tbl.headers = {"Term", "Estimate", "Std. Error", "t-stat", "p-value"};
        for (int j = 0; j < terms; ++j) {
            tbl.rows.push_back({term_names[static_cast<std::size_t>(j)], ols->beta(j), ols->std_error(j), ols->t_stat(j), ols->p_value(j)});
        }
        if (pz != 1.0) tbl.footnotes.push_back("Coefficients, R-squared and RMSE refer to " + power_label("Z", pz) + "; the plot is on the original scale.");

        const auto sx = st::math::compute_summary_stats(mn->cols[0]);
        const auto sy = st::math::compute_summary_stats(mn->cols[1]);
        const std::size_t g = 18;
        PlotSpec p;
        p.key = "plot";
        p.title = "Fitted Surface: " + mn->names[2];
        p.kind = PlotKind::Surface3D;
        p.matrix.assign(g, std::vector<double>(g, 0.0));
        for (std::size_t j = 0; j < g; ++j) {
            const double yv = sy.minimum + (sy.maximum - sy.minimum) * static_cast<double>(j) / static_cast<double>(g - 1);
            p.row_labels.push_back(fmt_num(yv, 4));
            for (std::size_t i = 0; i < g; ++i) {
                const double xv = sx.minimum + (sx.maximum - sx.minimum) * static_cast<double>(i) / static_cast<double>(g - 1);
                if (j == 0) p.col_labels.push_back(fmt_num(xv, 4));
                const double fit = design(xv, yv).dot(ols->beta.transpose());
                p.matrix[j][i] = pz == 1.0 ? fit : (pz == 0.0 ? std::exp(fit) : (fit > 0.0 ? std::pow(fit, 1.0 / pz) : kNaN));
            }
        }

        std::optional<PlotSpec> smooth_plot;
        ProcedureOutput out;
        out.procedure_id = "STATLETSURFACE";
        out.warnings = std::move(power_warnings);
        if (power_table) {
            out.scalars["x_power"] = q1;
            out.scalars["y_power"] = q2;
            out.scalars["z_power"] = pz;
        }
        note_dropped(out, mn->dropped_rows);
        if (req.option_bool("lowess", false)) {
            const double window = req.option_double("window", 50.0);
            if (!(window > 0.0 && window <= 100.0)) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "The LOWESS window must be between 0 and 100 percent.");
            }
            const auto q = std::clamp<std::size_t>(static_cast<std::size_t>(std::ceil(0.01 * window * static_cast<double>(n) - 1e-9)), 3, n);
            PlotSpec smooth;
            smooth.key = "lowess";
            smooth.title = "LOWESS Smooth: " + mn->names[2] + " (window " + fmt_num(window, 4) + "%)";
            smooth.kind = PlotKind::Surface3D;
            smooth.row_labels = p.row_labels;
            smooth.col_labels = p.col_labels;
            smooth.matrix.assign(g, std::vector<double>(g, 0.0));
            for (std::size_t j = 0; j < g; ++j) {
                job.throw_if_cancelled();
                const double yv = sy.minimum + (sy.maximum - sy.minimum) * static_cast<double>(j) / static_cast<double>(g - 1);
                for (std::size_t i = 0; i < g; ++i) {
                    const double xv = sx.minimum + (sx.maximum - sx.minimum) * static_cast<double>(i) / static_cast<double>(g - 1);
                    smooth.matrix[j][i] = lowess_at(mn->cols[0], mn->cols[1], mn->cols[2], sx.stddev, sy.stddev, xv, yv, q);
                }
            }
            smooth_plot = std::move(smooth);
        }
        out.title = p.title;
        out.scalars["r_squared"] = ols->r_squared;
        out.scalars["adj_r_squared"] = ols->adj_r_squared;
        out.scalars["rmse"] = ols->rmse;
        out.tables.push_back(std::move(tbl));
        if (power_table) out.tables.push_back(std::move(*power_table));
        out.plots.push_back(std::move(p));
        if (smooth_plot) out.plots.push_back(std::move(*smooth_plot));
        out.analysis_summary = "Surface fit (" + model + " model) for " + mn->names[2] + " (R^2 = " + fmt_num(ols->r_squared, 4) + ").";
        return out;
    }

private:
    // Powers of X, Y (least squares) and Z (Box-Cox) within [-5, 5]. All of them minimize the residual sum of squares of
    // the response (z^p - 1) / (p g^(p-1)), g = geometric mean, which makes different powers p comparable.
    static st::core::Result<std::array<double, 3>> optimal_powers(const MultiNum& data, int terms, std::array<double, 3> start, const std::string& which,
                                                                  std::vector<std::string>& warnings, st::core::JobContext& job) {
        constexpr double kLimit = 5.0;
        const auto n = static_cast<Eigen::Index>(data.cols[0].size());
        std::array<bool, 3> vary = {which != "response", which != "response", which != "predictors"};
        std::array<Eigen::ArrayXd, 3> logs;
        for (std::size_t k = 0; k < 3; ++k) {
            const Eigen::Map<const Eigen::ArrayXd> v(data.cols[k].data(), n);
            if ((v > 0.0).all()) {
                logs[k] = v.log();
                logs[k] -= logs[k].mean();  // in units of the geometric mean: the same model, without overflow
            } else if (vary[k]) {
                vary[k] = false;
                warnings.push_back("The power of " + data.names[k] + " was not optimized: this needs positive data.");
            }
        }
        if (!vary[0] && !vary[1] && !vary[2]) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "The powers cannot be optimized: this needs positive data.");
        }
        const auto transformed = [&](std::size_t k, double q) -> Eigen::ArrayXd {
            if (logs[k].size() == 0) return Eigen::Map<const Eigen::ArrayXd>(data.cols[k].data(), n).unaryExpr([q](double v) { return q == 1.0 ? v : (q == 0.0 ? std::log(v) : std::pow(v, q)); });
            if (std::abs(q) < 1e-12) return logs[k];
            return logs[k].unaryExpr([q](double l) { return std::expm1(q * l) / q; });
        };
        const auto [z_low, z_high] = std::minmax_element(data.cols[2].begin(), data.cols[2].end());
        if (*z_low == *z_high) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "The powers cannot be optimized: the response is constant.");
        }
        int calls = 0;
        const auto sse = [&](const std::array<double, 3>& q) {
            if (++calls % 16 == 0) job.throw_if_cancelled();
            const Eigen::ArrayXd a = transformed(0, q[0]), b = transformed(1, q[1]);
            Eigen::MatrixXd X(n, terms);
            X.col(0).setOnes();
            X.col(1) = a;
            X.col(2) = b;
            if (terms == 4) X.col(3) = a * b;
            if (terms == 6) {
                X.col(3) = a * a;
                X.col(4) = b * b;
                X.col(5) = a * b;
            }
            const Eigen::VectorXd y = transformed(2, q[2]);
            if (!X.allFinite() || !y.allFinite()) return std::numeric_limits<double>::infinity();
            for (int j = 0; j < terms; ++j) {
                if (const double len = X.col(j).norm(); len > 0.0) X.col(j) /= len;
            }
            Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(X);
            qr.setThreshold(1e-10);
            if (qr.rank() < terms) return std::numeric_limits<double>::infinity();
            const Eigen::VectorXd rotated = qr.householderQ().adjoint() * y;
            return rotated.tail(n - terms).squaredNorm();
        };

        // Whole powers first, then a pattern search from the three best of them.
        std::vector<std::pair<double, std::array<double, 3>>> grid;
        const auto values = [&](std::size_t k) {
            if (!vary[k]) return std::vector<double>{start[k]};
            std::vector<double> v;
            for (double q = -kLimit; q <= kLimit; q += 1.0) v.push_back(q);
            return v;
        };
        for (const double a : values(0)) for (const double b : values(1)) for (const double c : values(2)) {
            const std::array<double, 3> q = {a, b, c};
            if (const double s = sse(q); std::isfinite(s)) grid.emplace_back(s, q);
        }
        if (grid.empty()) {
            return st::core::make_error(st::core::ErrorCode::SingularMatrix,
                                        "The powers cannot be optimized: the model terms are linearly dependent (X or Y constant, collinear, or too few distinct values).");
        }
        std::sort(grid.begin(), grid.end());
        auto best = grid.front();
        for (std::size_t g = 0; g < std::min<std::size_t>(3, grid.size()); ++g) {
            auto at = grid[g];
            const auto attempt = [&](std::array<double, 3> q) {
                for (auto& v : q) v = std::clamp(v, -kLimit, kLimit);
                const double s = sse(q);
                if (!(s < at.first)) return false;
                at = {s, q};
                return true;
            };
            for (double step = 0.5; step > 1e-7; step *= 0.5) {
                for (int round = 0; round < 60; ++round) {
                    const auto before = at.second;
                    for (std::size_t k = 0; k < 3; ++k) {
                        if (!vary[k]) continue;
                        auto q = at.second;
                        q[k] += step;
                        if (attempt(q)) continue;
                        q = at.second;
                        q[k] -= step;
                        attempt(q);
                    }
                    if (at.second == before) break;
                    // Along the direction of the last improvement: valleys need not follow the axes.
                    std::array<double, 3> further = at.second;
                    for (std::size_t k = 0; k < 3; ++k) if (vary[k]) further[k] += at.second[k] - before[k];
                    attempt(further);
                }
            }
            if (at.first < best.first) best = at;
        }
        for (std::size_t k = 0; k < 3; ++k) {
            if (vary[k] && std::abs(best.second[k]) > kLimit - 1e-6) {
                warnings.push_back("The optimal power of " + data.names[k] + " lies at the end of the searched range (-5 to 5).");
            }
            if (std::abs(best.second[k]) < 1e-9) best.second[k] = 0.0;
        }
        return best.second;
    }

    // Local linear fit at (x0, y0) with tricube weights over the q nearest points; distances in standard deviations.
    static double lowess_at(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z,
                            double scale_x, double scale_y, double x0, double y0, std::size_t q) {
        const std::size_t n = x.size();
        std::vector<double> d(n);
        for (std::size_t i = 0; i < n; ++i) d[i] = std::hypot((x[i] - x0) / scale_x, (y[i] - y0) / scale_y);
        auto sorted = d;
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(q - 1), sorted.end());
        double h = sorted[q - 1];
        // Ties at the window edge would leave no weight at all; then the tied points count equally.
        const bool ties = std::none_of(d.begin(), d.end(), [h](double v) { return v < h; });
        std::vector<std::size_t> use;
        for (std::size_t i = 0; i < n; ++i) if (ties ? d[i] <= h : d[i] < h) use.push_back(i);
        Eigen::MatrixXd A(static_cast<Eigen::Index>(use.size()), 3);
        Eigen::VectorXd b(A.rows());
        for (std::size_t r = 0; r < use.size(); ++r) {
            const std::size_t i = use[r];
            const double u = ties ? 0.0 : d[i] / h;
            const double w = std::sqrt(std::pow(1.0 - u * u * u, 3));
            const auto row = static_cast<Eigen::Index>(r);
            A.row(row) << w, w * (x[i] - x0) / scale_x, w * (y[i] - y0) / scale_y;
            b(row) = w * z[i];
        }
        // Minimum-norm solution when the neighbours do not span a plane.
        return Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd>(A).solve(b)(0);
    }

    static std::string power_label(const std::string& name, double q) {
        return q == 1.0 ? name : (q == 0.0 ? "log(" + name + ")" : name + "^" + fmt_num(q, 4));
    }
};

// ============================================================================
// 14. STATLETTRANSFORM — Power Transformations Statlet (Box-Cox)
// ============================================================================
class StatletTransformProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETTRANSFORM", "Power Transformations Statlet", "Statlets/One-Variable/Power Transformations", "Statlets",
                         "Finds the Box-Cox power in [-2, 2] that maximizes the profile log-likelihood.",
                         {"statlet", "boxcox", "transform", "normality"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Positive numeric variable", {}}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"grid", "Box-Cox Lambda Scan", OutputKind::Table, true, {}},
            {"plot", "Transformed Histogram", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        if (col->values.size() < 4) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=4 observations.");
        for (double v : col->values) {
            if (v <= 0.0) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Box-Cox requires strictly positive values.");
        }

        const double n = static_cast<double>(col->values.size());
        double sum_log = 0.0;
        for (double v : col->values) sum_log += std::log(v);

        if (is_constant(col->values)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "All values are identical; there is nothing to transform.");
        }
        // Work with v / geometric mean: same likelihood, but powers of very large or small data stay finite.
        const double log_gm = sum_log / n;
        auto transform = [&](double lam) {
            std::vector<double> tx;
            tx.reserve(col->values.size());
            for (double v : col->values) {
                const double u = std::log(v) - log_gm;
                tx.push_back(std::abs(lam) < 1e-9 ? u : std::expm1(lam * u) / lam);
            }
            return tx;
        };
        auto loglik = [&](const std::vector<double>& tx) {
            const double var_mle = st::math::compute_summary_stats(tx).variance * (n - 1.0) / n;
            return var_mle > 0.0 && std::isfinite(var_mle) ? -0.5 * n * std::log(var_mle) - sum_log
                                                           : -std::numeric_limits<double>::infinity();
        };

        double best_lam = 1.0;
        double best_ll = -std::numeric_limits<double>::infinity();
        TableOutput tbl;
        tbl.key = "grid";
        tbl.title = "Box-Cox Profile Log-Likelihood";
        tbl.headers = {"Lambda", "Log-Likelihood", "Skewness", "Shapiro-Wilk p"};
        std::size_t skipped = 0;
        auto add_row = [&](double lam) {
            const auto tx = transform(lam);
            const double ll = loglik(tx);
            if (!std::isfinite(ll)) {
                ++skipped;
                return;
            }
            tbl.rows.push_back({lam, ll, st::math::compute_summary_stats(tx).skewness, normality_tests(tx).w_p});
            if (ll > best_ll) {
                best_ll = ll;
                best_lam = lam;
            }
        };
        for (int idx = -8; idx <= 8; ++idx) add_row(0.25 * static_cast<double>(idx));
        if (tbl.rows.empty()) {
            return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "No power in [-2, 2] can be evaluated for these data.");
        }
        // Golden-section search between the neighbours of the best grid value.
        double lo = std::max(-2.0, best_lam - 0.25), hi = std::min(2.0, best_lam + 0.25);
        const double golden = 0.5 * (std::sqrt(5.0) - 1.0);
        for (int it = 0; it < 60; ++it) {
            const double a = hi - golden * (hi - lo), b = lo + golden * (hi - lo);
            if (loglik(transform(a)) >= loglik(transform(b))) hi = b;
            else lo = a;
        }
        add_row(0.5 * (lo + hi));
        const std::vector<double> best_tx = transform(best_lam);

        const auto h = st::math::compute_histogram(best_tx, 0);
        PlotSpec p;
        p.key = "plot";
        p.title = "Transformed Data, scaled by the geometric mean (lambda=" + fmt_num(best_lam, 3) + ")";
        p.kind = PlotKind::Histogram;
        PlotSeries s;
        s.name = "Transformed";
        s.kind = PlotKind::Histogram;
        s.x = h.midpoints;
        for (std::size_t c : h.counts) s.y.push_back(static_cast<double>(c));
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "STATLETTRANSFORM";
        note_dropped(out, col->missing_count);
        if (skipped > 0) out.warnings.push_back(std::to_string(skipped) + " lambda value(s) could not be evaluated for data of this size.");
        if (std::abs(best_lam) > 1.999) out.warnings.push_back("The best lambda lies at the edge of the searched range [-2, 2].");
        out.title = "Power Transformations: " + col->name;
        out.scalars["best_lambda"] = best_lam;
        out.scalars["max_loglik"] = best_ll;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Optimal Box-Cox lambda for " + col->name + " is " + fmt_num(best_lam, 3) +
                               " (profile log-likelihood = " + fmt_num(best_ll, 4) + ").";
        return out;
    }
};

// ============================================================================
// 15. STATLETTRIVARIATE — Trivariate Density Statlet
// ============================================================================
class StatletTrivariateProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETTRIVARIATE", "Trivariate Density Statlet", "Statlets/Multivariate/Trivariate Density", "Statlets",
                         "Evaluates 3D Gaussian kernel density at sample points and displays high-density regions.",
                         {"statlet", "trivariate", "kde", "3d"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, true, "X variable", {}},
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Y variable", {}},
            {"Z", "Z Variable", InputKind::NumericColumn, true, "Z variable", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Trivariate Density Summary", OutputKind::Table, true, {}},
            {"plot", "Trivariate Density Scatter", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y"}), pick_input(req, {"Z"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=3 points.");

        for (const auto& c : mn->cols) {
            if (is_constant(c)) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData, "X, Y and Z must all vary; a density cannot be estimated.");
            }
        }
        const double fac = std::pow(static_cast<double>(n), -1.0 / 7.0);
        const auto sx = st::math::compute_summary_stats(mn->cols[0]);
        const auto sy = st::math::compute_summary_stats(mn->cols[1]);
        const auto sz = st::math::compute_summary_stats(mn->cols[2]);
        const double hx = sx.stddev * fac;
        const double hy = sy.stddev * fac;
        const double hz = sz.stddev * fac;
        // Cost grows with n^2; beyond this size the kernels sit on an even subsample of the rows.
        constexpr std::size_t kMaxKernels = 5000;
        const std::size_t step = (n + kMaxKernels - 1) / kMaxKernels;
        const std::size_t used = (n + step - 1) / step;
        const double norm = 1.0 / (std::pow(2.0 * kPi, 1.5) * static_cast<double>(used) * hx * hy * hz);

        std::vector<double> dens(n, 0.0);
        double dmax = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (i % 256 == 0) job.throw_if_cancelled();
            double acc = 0.0;
            for (std::size_t k = 0; k < n; k += step) {
                const double ux = (mn->cols[0][i] - mn->cols[0][k]) / hx;
                const double uy = (mn->cols[1][i] - mn->cols[1][k]) / hy;
                const double uz = (mn->cols[2][i] - mn->cols[2][k]) / hz;
                acc += std::exp(-0.5 * (ux * ux + uy * uy + uz * uz));
            }
            dens[i] = norm * acc;
            dmax = std::max(dmax, dens[i]);
        }

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Trivariate KDE Summary";
        tbl.headers = {"Parameter", "Value"};
        tbl.rows = {
            {"Points (n)", static_cast<std::int64_t>(n)},
            {"hx", hx}, {"hy", hy}, {"hz", hz}, {"Peak Sample Density", dmax}
        };

        PlotSpec p;
        p.key = "plot";
        p.title = "Trivariate Density: (" + mn->names[0] + ", " + mn->names[1] + ", " + mn->names[2] + ")";
        p.kind = PlotKind::Bubble;
        p.x_label = mn->names[0];
        p.y_label = mn->names[1];
        p.z_label = mn->names[2];
        PlotSeries s;
        s.name = "Density";
        s.kind = PlotKind::Bubble;
        s.x = mn->cols[0];
        s.y = mn->cols[1];
        s.z = dens;
        for (double d : dens) s.size.push_back(5.0 + 18.0 * (dmax > 0.0 ? d / dmax : 0.0));
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "STATLETTRIVARIATE";
        note_dropped(out, mn->dropped_rows);
        if (step > 1) out.warnings.push_back("The density uses every " + std::to_string(step) + "th row (" + std::to_string(used) + " of " + std::to_string(n) + ") as kernel centres.");
        out.title = p.title;
        out.scalars["peak_density"] = dmax;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Trivariate Gaussian KDE computed at " + std::to_string(n) + " points (peak=" + fmt_num(dmax, 4) + ").";
        return out;
    }
};

// ============================================================================
// 17-20. STATLETVISUALIZE1D / 2D / 3D / MV — Visualizers
// ============================================================================
class StatletVisualize1dProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETVISUALIZE1D", "One-Dimensional Visualizer", "Statlets/Visualizers/1D Visualizer", "Statlets",
                         "Combined 1D summary visualizer: descriptive metrics, histogram, KDE, and normality test.",
                         {"statlet", "visualizer", "1d"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric column", {}}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary", OutputKind::Table, true, {}},
            {"plot", "1D Visualizer", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        if (col->values.size() < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=3 values.");
        const auto s = st::math::compute_summary_stats(col->values);
        const auto h = st::math::compute_histogram(col->values, 0);
        const auto kde = st::math::compute_kde(col->values, 64);

        const auto nt = normality_tests(col->values);

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "1D Summary";
        tbl.headers = {"Statistic", "Value"};
        tbl.rows = {{"n", static_cast<std::int64_t>(s.count)}, {"Mean", s.mean}, {"Median", s.median},
                    {"Std. Dev.", s.stddev}, {"Skewness", s.skewness}, {"Kurtosis", s.kurtosis},
                    {"Shapiro-Wilk W", nt.w}, {"Shapiro-Wilk p-value", nt.w_p},
                    {"Anderson-Darling A2*", nt.a2_star}, {"Anderson-Darling p-value", nt.a2_p}};

        PlotSpec p;
        p.key = "plot";
        p.title = "1D Visualizer: " + col->name;
        p.kind = PlotKind::Histogram;
        PlotSeries b; b.name = "Histogram"; b.kind = PlotKind::Histogram; b.x = h.midpoints;
        for (std::size_t c : h.counts) b.y.push_back(static_cast<double>(c));
        PlotSeries k; k.name = "KDE"; k.kind = PlotKind::Line; k.show_markers = false; k.show_line = true; k.color = "#DC2626";
        k.x = kde.x;
        const double sc = static_cast<double>(s.count) * h.bin_width;
        for (double d : kde.density) k.y.push_back(d * sc);
        p.series.push_back(std::move(b));
        if (!is_constant(col->values)) p.series.push_back(std::move(k));

        ProcedureOutput out;
        out.procedure_id = "STATLETVISUALIZE1D";
        if (!nt.note.empty()) out.warnings.push_back(nt.note);
        note_dropped(out, col->missing_count);
        out.title = p.title;
        out.scalars["mean"] = s.mean;
        out.scalars["stddev"] = s.stddev;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "1D Visualizer for " + col->name + " (mean=" + fmt_num(s.mean, 4) + ", SD=" + fmt_num(s.stddev, 4) + ").";
        return out;
    }
};

class StatletVisualize2dProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETVISUALIZE2D", "Two-Dimensional Visualizer", "Statlets/Visualizers/2D Visualizer", "Statlets",
                         "2D scatter visualizer with correlation statistics and marginal summary.",
                         {"statlet", "visualizer", "2d"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, true, "X variable", {}},
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Y variable", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "2D Summary", OutputKind::Table, true, {}},
            {"plot", "2D Visualizer", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y", "Data"})});
        if (!mn) return mn.error();
        if (mn->row_indices.size() < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=2 pairs.");
        const double r = pearson_or_nan(mn->cols[0], mn->cols[1]);
        const double rho = spearman_or_nan(mn->cols[0], mn->cols[1]);

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Bivariate Summary";
        tbl.headers = {"Metric", "Value"};
        tbl.rows = {{"Pairs", static_cast<std::int64_t>(mn->row_indices.size())}, {"Pearson r", r}, {"Spearman rho", rho}};

        PlotSpec p;
        p.key = "plot";
        p.title = "2D Visualizer: " + mn->names[1] + " vs " + mn->names[0];
        p.kind = PlotKind::Scatter;
        p.x_label = mn->names[0];
        p.y_label = mn->names[1];
        PlotSeries s; s.name = "Data"; s.x = mn->cols[0]; s.y = mn->cols[1];
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "STATLETVISUALIZE2D";
        note_dropped(out, mn->dropped_rows);
        out.title = p.title;
        out.scalars["r"] = r;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "2D Visualizer: r=" + fmt_num(r, 4) + ", Spearman rho=" + fmt_num(rho, 4) + ".";
        return out;
    }
};

class StatletVisualize3dProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETVISUALIZE3D", "Three-Dimensional Visualizer", "Statlets/Visualizers/3D Visualizer", "Statlets",
                         "3D point cloud with summary statistics.",
                         {"statlet", "visualizer", "3d"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X", InputKind::NumericColumn, true, "X variable", {}},
            {"Y", "Y", InputKind::NumericColumn, true, "Y variable", {}},
            {"Z", "Z", InputKind::NumericColumn, true, "Z variable", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "3D Summary", OutputKind::Table, true, {}},
            {"plot", "3D Visualizer", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y"}), pick_input(req, {"Z"})});
        if (!mn) return mn.error();
        if (mn->row_indices.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No 3D rows.");
        const auto sz = st::math::compute_summary_stats(mn->cols[2]);
        const double span = sz.range > 0.0 ? sz.range : 1.0;

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "3D Variable Summary";
        tbl.headers = {"Variable", "Min", "Mean", "Max", "Std. Dev."};
        for (std::size_t j = 0; j < 3; ++j) {
            const auto s = st::math::compute_summary_stats(mn->cols[j]);
            tbl.rows.push_back({mn->names[j], s.minimum, s.mean, s.maximum, s.stddev});
        }

        PlotSpec p;
        p.key = "plot";
        p.title = "3D Visualizer";
        p.kind = PlotKind::Bubble;
        p.x_label = mn->names[0]; p.y_label = mn->names[1]; p.z_label = mn->names[2];
        PlotSeries s; s.name = "3D Cloud"; s.kind = PlotKind::Bubble;
        s.x = mn->cols[0]; s.y = mn->cols[1]; s.z = mn->cols[2];
        for (double v : s.z) s.size.push_back(5.0 + 18.0 * (v - sz.minimum) / span);
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "STATLETVISUALIZE3D";
        note_dropped(out, mn->dropped_rows);
        out.title = p.title;
        out.scalars["n"] = static_cast<double>(mn->row_indices.size());
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "3D Visualizer displaying " + std::to_string(mn->row_indices.size()) + " observations.";
        return out;
    }
};

class StatletVisualizeMvProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETVISUALIZEMV", "Multivariate Visualizer", "Statlets/Visualizers/Multivariate Visualizer", "Statlets",
                         "Correlation matrix of several variables as a table and heat map.",
                         {"statlet", "visualizer", "multivariate"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Variables", InputKind::NumericColumnList, true, "Two or more numeric columns", {}}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"corr", "Correlation Matrix", OutputKind::Table, true, {}},
            {"plot", "Multivariate Heatmap", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, pick_input_list(req, {"Data", "Columns", "Variables"}));
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        const std::size_t k = mn->cols.size();
        if (k < 2 || n < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=2 variables and >=2 rows.");
        Eigen::MatrixXd M(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
        for (std::size_t j = 0; j < k; ++j)
            for (std::size_t i = 0; i < n; ++i)
                M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = mn->cols[j][i];
        const auto R = st::math::correlation_matrix(M);

        TableOutput tbl;
        tbl.key = "corr";
        tbl.title = "Correlation Matrix";
        tbl.headers.push_back("Variable");
        for (const auto& name : mn->names) tbl.headers.push_back(name);
        PlotSpec p;
        p.key = "plot";
        p.title = "Multivariate Correlation Heatmap";
        p.kind = PlotKind::Heatmap;
        p.row_labels = mn->names;
        p.col_labels = mn->names;
        p.matrix.assign(k, std::vector<double>(k, 0.0));
        for (std::size_t r = 0; r < k; ++r) {
            std::vector<CellValue> row; row.push_back(mn->names[r]);
            for (std::size_t c = 0; c < k; ++c) {
                const bool defined = !is_constant(mn->cols[r]) && !is_constant(mn->cols[c]);
                const double val = !defined ? kNaN : (r == c ? 1.0 : R(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)));
                row.push_back(val);
                p.matrix[r][c] = val;
            }
            tbl.rows.push_back(std::move(row));
        }

        ProcedureOutput out;
        out.procedure_id = "STATLETVISUALIZEMV";
        note_dropped(out, mn->dropped_rows);
        out.title = p.title;
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["k"] = static_cast<double>(k);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Multivariate Visualizer for " + std::to_string(k) + " variables (n=" + std::to_string(n) + ").";
        return out;
    }
};

// ============================================================================
// 23. STATLETWINDROSE — Wind Rose Statlet
// ============================================================================
class StatletWindRoseProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETWINDROSE", "Wind Rose Statlet", "Statlets/Specialized/Wind Rose", "Statlets",
                         "Frequency of directions by compass sector, 0 degrees at the top and clockwise, with petals split by speed.",
                         {"statlet", "windrose", "polar", "directional"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Direction", "Direction (degrees)", InputKind::NumericColumn, true, "Compass bearing 0..360", {}},
            {"Speed", "Speed / Magnitude", InputKind::NumericColumn, false, "Optional wind speed column", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"sectors", "Compass Sectors", OptionKind::Int, 16, 4, 36, true, {}, "Number of directional bins; the first is centred on north"},
                {"speed_classes", "Speed Classes", OptionKind::Int, 4, 1, 10, true, {}, "Equal-width speed ranges shown in each petal"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Sector Frequency Table", OutputKind::Table, true, {}},
            {"plot", "Wind Rose", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto dir = get_numeric_col(db, req, pick_input(req, {"Direction", "Angle", "Data"}));
        if (!dir) return dir.error();
        if (dir->values.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No direction data.");
        const auto sc_r = resolve_optional(db, req, {"Speed", "Magnitude"});
        if (!sc_r) return sc_r.error();
        const st::model::Column* sc = *sc_r;
        if (sc && sc->type == st::model::ColumnType::Text) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column is not numeric: " + sc->name);
        }
        const auto sec_r = bounded_int(req, "sectors", 16, 4, 36);
        if (!sec_r) return sec_r.error();
        const auto cls_r = bounded_int(req, "speed_classes", 4, 1, 10);
        if (!cls_r) return cls_r.error();
        const auto sec = static_cast<std::size_t>(*sec_r);
        const double width = 360.0 / static_cast<double>(sec);

        const std::size_t n = dir->values.size();
        std::vector<double> speed(n, kNaN);
        double max_speed = 0.0;
        std::size_t no_speed = 0;
        for (std::size_t i = 0; sc && i < n; ++i) {
            const double sp = sc->as_double(dir->row_indices[i]);
            if (!st::core::is_finite_data(sp)) {
                ++no_speed;
                continue;
            }
            if (sp < 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Speed must not be negative (row " + std::to_string(dir->row_indices[i] + 1) + ").");
            }
            speed[i] = sp;
            max_speed = std::max(max_speed, sp);
        }
        const std::size_t k = sc && max_speed > 0.0 ? static_cast<std::size_t>(*cls_r) : 1;
        const double class_width = max_speed / static_cast<double>(k);

        // counts[class][sector]; the last class holds rows without a speed.
        std::vector<std::vector<std::size_t>> counts(k + 1, std::vector<std::size_t>(sec, 0));
        std::vector<std::size_t> total(sec, 0), with_speed(sec, 0);
        std::vector<double> sum_spd(sec, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            double ang = std::fmod(dir->values[i], 360.0);
            if (ang < 0.0) ang += 360.0;
            const std::size_t b = static_cast<std::size_t>(std::floor(ang / width + 0.5)) % sec;
            ++total[b];
            std::size_t c = sc ? k : 0;
            if (std::isfinite(speed[i])) {
                ++with_speed[b];
                sum_spd[b] += speed[i];
                c = class_width > 0.0 ? std::min(k - 1, static_cast<std::size_t>(speed[i] / class_width)) : 0;
            }
            ++counts[c][b];
        }

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Directional Sector Breakdown";
        tbl.headers = {"Direction", "Center (deg)", "Count", "Percent (%)", "Mean Speed"};
        for (std::size_t b = 0; b < sec; ++b) {
            tbl.rows.push_back({direction_name(b, sec), width * static_cast<double>(b), static_cast<std::int64_t>(total[b]),
                                100.0 * static_cast<double>(total[b]) / static_cast<double>(n),
                                with_speed[b] > 0 ? sum_spd[b] / static_cast<double>(with_speed[b]) : kNaN});
        }

        PlotSpec p;
        p.key = "plot";
        p.title = "Wind Rose (" + std::to_string(sec) + " sectors)";
        p.kind = PlotKind::Polar;
        std::vector<double> radius(sec, 0.0);
        for (std::size_t c = 0; c <= k; ++c) {
            if (std::all_of(counts[c].begin(), counts[c].end(), [](std::size_t v) { return v == 0; })) continue;
            PlotSeries s;
            if (!sc) s.name = "Frequency (%)";
            else if (c == k) s.name = "Speed missing";
            else s.name = fmt_num(class_width * static_cast<double>(c), 4) + " - " + fmt_num(class_width * static_cast<double>(c + 1), 4);
            s.kind = PlotKind::Polar;
            s.color = palette_color(c);
            for (std::size_t b = 0; b < sec; ++b) {
                const double pct = 100.0 * static_cast<double>(counts[c][b]) / static_cast<double>(n);
                const double centre = width * static_cast<double>(b);
                s.lower.push_back(radius[b]);
                radius[b] += pct;
                s.upper.push_back(radius[b]);
                s.x.push_back(radius[b] * std::sin(centre * kPi / 180.0));
                s.y.push_back(radius[b] * std::cos(centre * kPi / 180.0));
                s.z.push_back(pct);
                s.extra.push_back(centre);
                s.size.push_back(width);
                s.labels.push_back(direction_name(b, sec));
            }
            p.series.push_back(std::move(s));
        }

        ProcedureOutput out;
        out.procedure_id = "STATLETWINDROSE";
        out.title = p.title;
        note_dropped(out, dir->missing_count);
        if (no_speed > 0) out.warnings.push_back(std::to_string(no_speed) + " row(s) without a speed are counted by direction but left out of the mean speeds.");
        out.scalars["sectors"] = static_cast<double>(sec);
        out.scalars["n"] = static_cast<double>(n);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Wind rose of " + std::to_string(n) + " directional readings in " + std::to_string(sec) + " sectors.";
        return out;
    }

private:
    static std::string direction_name(std::size_t b, std::size_t sec) {
        static const char* kNames[] = {"N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                                       "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"};
        if (16 % sec == 0) return kNames[b * (16 / sec)];
        return fmt_num(360.0 * static_cast<double>(b) / static_cast<double>(sec), 4) + "°";
    }
};

// ============================================================================
// 24. DATATABLE — Data Viewer
// ============================================================================
class DataTableProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("DATATABLE", "Data Viewer", "Tools/Data Viewer", "Tools",
                         "Displays a tabular preview and column schema summary of the active datasheet.",
                         {"tools", "data", "viewer", "table"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Columns", "Columns (optional)", InputKind::AnyColumnList, false, "Subset of columns to preview", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {{"max_rows", "Max Preview Rows", OptionKind::Int, 50, 1, 5000, true, {}, "Maximum rows to display"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"schema", "Column Schema", OutputKind::Table, true, {}},
            {"preview", "Data Preview", OutputKind::Table, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto& sheet = db.active_sheet();
        if (sheet.columns.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Active datasheet is empty.");

        const auto req_cols = pick_input_list(req, {"Columns", "Data"});
        std::vector<const st::model::Column*> cols;
        if (req_cols.empty()) {
            for (const auto& c : sheet.columns) cols.push_back(&c);
        } else {
            for (const auto& name : req_cols) {
                const auto* c = db.resolve_column(name);
                if (!c) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + name);
                cols.push_back(c);
            }
        }
        const auto max_rows = bounded_int(req, "max_rows", 50, 1, 5000);
        if (!max_rows) return max_rows.error();
        std::vector<std::size_t> rows;
        for (std::size_t r = 0; r < sheet.row_count(); ++r) {
            if (!req.is_row_excluded(r)) rows.push_back(r);
        }

        TableOutput t_schema;
        t_schema.key = "schema";
        t_schema.title = "Datasheet Schema";
        t_schema.headers = {"Column", "Type", "Rows", "Missing"};
        for (const auto* c : cols) {
            std::size_t miss = 0;
            for (std::size_t r : rows) if (c->is_missing(r)) ++miss;
            std::string type_s = c->type == st::model::ColumnType::Numeric ? "Numeric"
                               : (c->type == st::model::ColumnType::DateTime ? "DateTime" : "Text");
            t_schema.rows.push_back({c->name, type_s, static_cast<std::int64_t>(rows.size()), static_cast<std::int64_t>(miss)});
        }

        const std::size_t max_r = std::min(rows.size(), static_cast<std::size_t>(*max_rows));
        TableOutput t_prev;
        t_prev.key = "preview";
        t_prev.title = "Data Preview (first " + std::to_string(max_r) + " rows)";
        for (const auto* c : cols) t_prev.headers.push_back(c->name);
        for (std::size_t i = 0; i < max_r; ++i) {
            const std::size_t r = rows[i];
            std::vector<CellValue> row;
            for (const auto* c : cols) {
                if (c->is_missing(r)) row.push_back(std::monostate{});
                else if (c->type == st::model::ColumnType::Numeric) row.push_back(c->as_double(r));
                else row.push_back(c->as_string(r));
            }
            t_prev.rows.push_back(std::move(row));
        }

        ProcedureOutput out;
        out.procedure_id = "DATATABLE";
        out.title = "Data Viewer: " + sheet.name;
        out.scalars["rows"] = static_cast<double>(rows.size());
        out.scalars["cols"] = static_cast<double>(cols.size());
        if (max_r < rows.size()) out.warnings.push_back("Showing " + std::to_string(max_r) + " of " + std::to_string(rows.size()) + " rows; raise 'max_rows' to see more.");
        out.tables.push_back(std::move(t_schema));
        out.tables.push_back(std::move(t_prev));
        out.analysis_summary = "Datasheet '" + sheet.name + "' has " + std::to_string(rows.size()) +
                               " selected rows (of " + std::to_string(sheet.row_count()) + ") and " + std::to_string(cols.size()) + " columns.";
        return out;
    }
};

// ============================================================================
// 25. BIGDATA — Big Data Profiling & Summary
// ============================================================================
class BigDataProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("BIGDATA", "Big Data", "Tools/Big Data", "Tools",
                         "High-level profiling of large datasets: row/column counts, missingness, memory footprint, and numeric summaries.",
                         {"tools", "bigdata", "profiling"});
    }
    std::vector<InputFieldSpec> inputs() const override { return {}; }
    std::vector<OutputPaneSpec> outputs() const override {
        return {{"profile", "Dataset Profile", OutputKind::Table, true, {}}};
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        const auto& sheet = db.active_sheet();
        std::vector<std::size_t> rows;
        for (std::size_t r = 0; r < sheet.row_count(); ++r) {
            if (!req.is_row_excluded(r)) rows.push_back(r);
        }
        TableOutput tbl;
        tbl.key = "profile";
        tbl.title = "Column Profile Summary";
        tbl.headers = {"Column", "Type", "Valid", "Missing", "Mean", "Std. Dev.", "Min", "Max"};
        std::size_t total_cells = 0, total_miss = 0;
        for (const auto& c : sheet.columns) {
            job.throw_if_cancelled();
            std::size_t miss = 0;
            std::vector<double> vals;
            for (std::size_t r : rows) {
                if (c.is_missing(r)) ++miss;
                else if (c.type == st::model::ColumnType::Numeric && std::isfinite(c.as_double(r))) vals.push_back(c.as_double(r));
            }
            total_cells += rows.size();
            total_miss += miss;
            if (c.type == st::model::ColumnType::Numeric) {
                const auto s = st::math::compute_summary_stats(vals);
                tbl.rows.push_back({c.name, std::string("Numeric"),
                                    static_cast<std::int64_t>(s.count), static_cast<std::int64_t>(miss),
                                    s.count > 0 ? s.mean : kNaN, s.count > 1 ? s.stddev : kNaN,
                                    s.count > 0 ? s.minimum : kNaN, s.count > 0 ? s.maximum : kNaN});
            } else {
                tbl.rows.push_back({c.name, std::string(c.type == st::model::ColumnType::DateTime ? "DateTime" : "Text"),
                                    static_cast<std::int64_t>(rows.size() - miss), static_cast<std::int64_t>(miss),
                                    std::monostate{}, std::monostate{}, std::monostate{}, std::monostate{}});
            }
        }
        const double est_bytes = static_cast<double>(total_cells) * 8.0;
        ProcedureOutput out;
        out.procedure_id = "BIGDATA";
        out.title = "Big Data Profile: " + sheet.name;
        out.scalars["rows"] = static_cast<double>(rows.size());
        out.scalars["cols"] = static_cast<double>(sheet.columns.size());
        out.scalars["missing_cells"] = static_cast<double>(total_miss);
        out.scalars["est_bytes"] = est_bytes;
        out.tables.push_back(std::move(tbl));
        out.analysis_summary = "Profiled " + std::to_string(rows.size()) + " rows x " +
                               std::to_string(sheet.columns.size()) + " columns (" +
                               std::to_string(total_miss) + " missing cells, ~" +
                               fmt_num(est_bytes / 1024.0, 4) + " KB numeric equivalent).";
        return out;
    }
};

}  // namespace

void register_statlets_tools_procedures(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<StatletBivariateProc>());
    registry.register_procedure(std::make_shared<StatletCapabilityProc>());
    registry.register_procedure(std::make_shared<StatletControlProc>());
    registry.register_procedure(std::make_shared<StatletFractalProc>());
    registry.register_procedure(std::make_shared<StatletHistogramProc>());
    registry.register_procedure(std::make_shared<StatletKrigingProc>());
    registry.register_procedure(std::make_shared<StatletMviolinProc>());
    registry.register_procedure(std::make_shared<StatletOhlcProc>());
    registry.register_procedure(std::make_shared<StatletRegressionProc>());
    registry.register_procedure(std::make_shared<StatletSamSizeProc>());
    registry.register_procedure(std::make_shared<StatletSmoothingProc>());
    registry.register_procedure(std::make_shared<StatletSpiralProc>());
    registry.register_procedure(std::make_shared<StatletSurfaceProc>());
    registry.register_procedure(std::make_shared<StatletTransformProc>());
    registry.register_procedure(std::make_shared<StatletTrivariateProc>());
    registry.register_procedure(std::make_shared<StatletVisualize1dProc>());
    registry.register_procedure(std::make_shared<StatletVisualize2dProc>());
    registry.register_procedure(std::make_shared<StatletVisualize3dProc>());
    registry.register_procedure(std::make_shared<StatletVisualizeMvProc>());
    registry.register_procedure(std::make_shared<StatletWindRoseProc>());
    registry.register_procedure(std::make_shared<DataTableProc>());
    registry.register_procedure(std::make_shared<BigDataProc>());
}

}  // namespace st::proc
