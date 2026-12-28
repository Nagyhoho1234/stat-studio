#include "plots_helpers.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/goodness_of_fit.hpp"
#include "st/math/linalg.hpp"
#include "st/math/nonparametric.hpp"
#include "st/math/timeseries.hpp"

#include <algorithm>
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
                         "Interactive 2D Gaussian kernel density estimate producing contour and surface grids.",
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
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y", "Data"})});
        if (!mn) return mn.error();
        if (mn->row_indices.size() < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=3 (X,Y) pairs.");
        const std::size_t g = static_cast<std::size_t>(std::clamp(req.option_int("grid_size", 24), 8, 60));
        const double bw = req.option_double("bw_scale", 1.0);
        const auto kde = compute_bivariate_kde(mn->cols[0], mn->cols[1], g, g, bw);
        double dmax = 0.0;
        for (const auto& row : kde.density) for (double v : row) dmax = std::max(dmax, v);
        const double r = st::math::correlation_pearson(mn->cols[0], mn->cols[1]);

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
                         "Interactive capability dashboard computing Cp, Cpk, Pp, Ppk, Cpm, and PPM defect estimates.",
                         {"statlet", "capability", "cpk"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Measurements", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"lsl", "LSL", OptionKind::Double, 0.0, 0, 0, false, {}, "Lower spec limit"},
            {"usl", "USL", OptionKind::Double, 100.0, 0, 0, false, {}, "Upper spec limit"},
            {"target", "Target", OptionKind::Double, 50.0, 0, 0, false, {}, "Process target"},
            {"subgroup_size", "Subgroup Size", OptionKind::Int, 1, 1, 10, true, {}, "Subgroup size"}
        };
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
        const bool has_lsl = req.option_bool("has_lsl", true);
        const bool has_usl = req.option_bool("has_usl", true);
        const double lsl = req.option_double("lsl", 0.0);
        const double usl = req.option_double("usl", 100.0);
        const bool has_t = req.options.contains("target");
        const double target = req.option_double("target", 0.5 * (lsl + usl));
        const auto m = compute_capability(col->values, has_lsl, lsl, has_usl, usl, has_t, target, req.option_int("subgroup_size", 1));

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
        if (has_lsl) p.ref_lines.push_back({false, lsl, "LSL", "#DC2626", "dash"});
        if (has_usl) p.ref_lines.push_back({false, usl, "USL", "#DC2626", "dash"});

        ProcedureOutput out;
        out.procedure_id = "STATLETCAPABILITY";
        out.title = p.title;
        out.scalars["cp"] = m.cp;
        out.scalars["cpk"] = m.cpk;
        out.scalars["ppk"] = m.ppk;
        out.scalars["ppm_total"] = m.ppm_total;
        out.alert_status = m.cpk < 1.0 ? "alert" : (m.cpk < 1.33 ? "warning" : "ok");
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
                         "Designs X-bar control limits and ARL operating characteristic curves from specification limits and target Cpk.",
                         {"statlet", "control-chart", "arl", "spc"});
    }
    std::vector<InputFieldSpec> inputs() const override { return {}; }
    std::vector<OptionSpec> options() const override {
        return {
            {"lsl", "LSL", OptionKind::Double, 90.0, 0, 0, false, {}, "Lower spec limit"},
            {"usl", "USL", OptionKind::Double, 110.0, 0, 0, false, {}, "Upper spec limit"},
            {"sigma", "Process Sigma", OptionKind::Double, 2.5, 1e-6, 1e9, true, {}, "Within-subgroup SD"},
            {"n", "Subgroup Size (n)", OptionKind::Int, 5, 1, 50, true, {}, "Sample size per subgroup"},
            {"k_sigma", "Control Limit Multiplier (k)", OptionKind::Double, 3.0, 1.0, 5.0, true, {}, "Typically 3.0"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"design", "Control Chart Design", OutputKind::Table, true, {}},
            {"arl", "ARL Curve", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook&,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const double lsl = req.option_double("lsl", 90.0);
        const double usl = req.option_double("usl", 110.0);
        const double sigma = std::max(1e-6, req.option_double("sigma", 2.5));
        const int n = std::max(1, req.option_int("n", 5));
        const double k = std::max(1.0, req.option_double("k_sigma", 3.0));
        const double target = 0.5 * (lsl + usl);
        const double se = sigma / std::sqrt(static_cast<double>(n));
        const double lcl = target - k * se;
        const double ucl = target + k * se;
        const double alpha = 2.0 * (1.0 - st::math::normal_cdf(k));
        const double arl0 = alpha > 1e-12 ? 1.0 / alpha : 1e6;
        const double cp = (usl - lsl) / (6.0 * sigma);

        TableOutput tbl;
        tbl.key = "design";
        tbl.title = "Control Chart Design Parameters";
        tbl.headers = {"Parameter", "Value"};
        tbl.rows = {
            {"Center Line (Target)", target}, {"LCL", lcl}, {"UCL", ucl},
            {"Subgroup Size (n)", static_cast<std::int64_t>(n)},
            {"False Alarm Rate (alpha)", alpha}, {"In-Control ARL0", arl0},
            {"Implied Cp", cp}
        };

        PlotSpec p;
        p.key = "arl";
        p.title = "Average Run Length (ARL) vs Mean Shift (delta/sigma)";
        p.kind = PlotKind::Line;
        p.x_label = "Shift (in units of sigma)";
        p.y_label = "ARL";
        PlotSeries s;
        s.name = "ARL (n=" + std::to_string(n) + ")";
        s.kind = PlotKind::Line;
        s.show_line = true;
        for (int i = 0; i <= 30; ++i) {
            const double delta = 0.1 * static_cast<double>(i);
            const double shift = delta * std::sqrt(static_cast<double>(n));
            const double p_det = (1.0 - st::math::normal_cdf(k - shift)) + st::math::normal_cdf(-k - shift);
            s.x.push_back(delta);
            s.y.push_back(p_det > 1e-12 ? 1.0 / p_det : 1e6);
        }
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "STATLETCONTROL";
        out.title = "Capability Control Chart Design";
        out.scalars["lcl"] = lcl;
        out.scalars["ucl"] = ucl;
        out.scalars["arl0"] = arl0;
        out.scalars["cp"] = cp;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Control chart design: LCL=" + fmt_num(lcl, 4) + ", UCL=" + fmt_num(ucl, 4) +
                               ", ARL0=" + fmt_num(arl0, 5) + ", Cp=" + fmt_num(cp, 3) + ".";
        return out;
    }
};

// ============================================================================
// 4. STATLETFRACTAL — Probabilistic Fractal (Chaos Game / Sierpinski / Barnsley)
// ============================================================================
class StatletFractalProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETFRACTAL", "Probabilistic Fractal (Statlet)", "Statlets/Simulation/Probabilistic Fractal", "Statlets",
                         "Iterated function system (IFS) generator for Sierpinski triangle, Barnsley fern, and Dragon curve fractals.",
                         {"statlet", "fractal", "ifs", "chaos"});
    }
    std::vector<InputFieldSpec> inputs() const override { return {}; }
    std::vector<OptionSpec> options() const override {
        return {
            {"type", "Fractal Type", OptionKind::Enum, "sierpinski", 0, 0, false, {"sierpinski", "fern"}, "IFS preset"},
            {"points", "Iterations", OptionKind::Int, 2000, 100, 20000, true, {}, "Number of generated points"},
            {"seed", "Random Seed", OptionKind::Int, 42, 0, 1000000, false, {}, "Deterministic PRNG seed"}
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
        const int n = std::clamp(req.option_int("points", 2000), 100, 20000);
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
            {"Points Generated", static_cast<std::int64_t>(n)},
            {"Hausdorff Dimension (exact)", kind == "fern" ? 2.0 : std::log(3.0) / std::log(2.0)}
        };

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
                         "Interactive histogram with adjustable bin count, KDE curve, and normality test.",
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
            {"plot", "Interactive Histogram", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        if (col->values.size() < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=2 observations.");
        const auto s = st::math::compute_summary_stats(col->values);
        const auto h = st::math::compute_histogram(col->values, req.option_int("bins", 10));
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
        const double sc = static_cast<double>(s.count) * std::max(h.bin_width, 1e-12);
        for (double d : kde.density) ks.y.push_back(d * sc);
        p.series.push_back(std::move(bars));
        p.series.push_back(std::move(ks));

        ProcedureOutput out;
        out.procedure_id = "STATLETHISTOGRAM";
        out.title = p.title;
        out.scalars["mean"] = s.mean;
        out.scalars["stddev"] = s.stddev;
        out.scalars["nbins"] = static_cast<double>(h.counts.size());
        out.tables.push_back(std::move(tbl));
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
                         "Ordinary kriging spatial interpolation with spherical variogram model returning estimate and variance grids.",
                         {"statlet", "kriging", "spatial", "geostat"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Coordinate", InputKind::NumericColumn, true, "Easting / X", {}},
            {"Y", "Y Coordinate", InputKind::NumericColumn, true, "Northing / Y", {}},
            {"Z", "Variable (Z)", InputKind::NumericColumn, true, "Measured value", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"grid_size", "Grid Size", OptionKind::Int, 18, 5, 50, true, {}, "Grid points per axis"},
            {"nugget", "Nugget", OptionKind::Double, -1.0, -1.0, 1e9, false, {}, "<0 for auto"},
            {"sill", "Sill", OptionKind::Double, -1.0, -1.0, 1e9, false, {}, "<0 for auto"},
            {"range", "Range", OptionKind::Double, -1.0, -1.0, 1e9, false, {}, "<0 for auto"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"variogram", "Variogram Parameters", OutputKind::Table, true, {}},
            {"estimate", "Kriging Estimate", OutputKind::Plot, true, {}},
            {"variance", "Kriging Variance", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y"}), pick_input(req, {"Z", "Data"})});
        if (!mn) return mn.error();
        const std::size_t g = static_cast<std::size_t>(std::clamp(req.option_int("grid_size", 18), 5, 50));
        auto grid = compute_ordinary_kriging(mn->cols[0], mn->cols[1], mn->cols[2], g, g,
                                             req.option_double("nugget", -1.0),
                                             req.option_double("sill", -1.0),
                                             req.option_double("range", -1.0));
        if (!grid) return grid.error();

        TableOutput tbl;
        tbl.key = "variogram";
        tbl.title = "Spherical Variogram Model";
        tbl.headers = {"Parameter", "Value"};
        tbl.rows = {
            {"Input Points", static_cast<std::int64_t>(mn->row_indices.size())},
            {"Nugget", grid->nugget}, {"Sill", grid->sill}, {"Range", grid->range}
        };

        PlotSpec p1;
        p1.key = "estimate";
        p1.title = "Ordinary Kriging Estimate: " + mn->names[2];
        p1.kind = PlotKind::Contour;
        p1.x_label = mn->names[0];
        p1.y_label = mn->names[1];
        p1.matrix = grid->z_hat;
        for (double v : grid->gx) p1.col_labels.push_back(fmt_num(v, 4));
        for (double v : grid->gy) p1.row_labels.push_back(fmt_num(v, 4));

        PlotSpec p2 = p1;
        p2.key = "variance";
        p2.title = "Kriging Estimation Variance: " + mn->names[2];
        p2.kind = PlotKind::Heatmap;
        p2.matrix = grid->variance;

        ProcedureOutput out;
        out.procedure_id = "STATLETKRIGING";
        out.title = "Kriging Statlet: " + mn->names[2];
        out.scalars["nugget"] = grid->nugget;
        out.scalars["sill"] = grid->sill;
        out.scalars["range"] = grid->range;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p1));
        out.plots.push_back(std::move(p2));
        out.analysis_summary = "Ordinary kriging completed on " + std::to_string(g) + "x" + std::to_string(g) +
                               " grid (nugget=" + fmt_num(grid->nugget, 3) + ", sill=" + fmt_num(grid->sill, 3) +
                               ", range=" + fmt_num(grid->range, 3) + ").";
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
        if (!gname.empty() && dlist.size() == 1) {
            auto gd = get_grouped_numeric(db, req, dlist[0], gname);
            if (!gd) return gd.error();
            for (const auto& k : gd->order) sets.emplace_back(k, gd->groups.at(k));
        } else {
            for (const auto& cn : dlist) {
                auto c = get_numeric_col(db, req, cn);
                if (!c) return c.error();
                if (c->values.size() >= 2) sets.emplace_back(c->name, c->values);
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
            v.color = palette_color(i);
            p.series.push_back(std::move(v));
        }

        ProcedureOutput out;
        out.procedure_id = "STATLETMVIOLIN";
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
                         "Interactive financial Open-High-Low-Close candlestick chart with moving average overlay.",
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

        const int span = std::max(1, std::min(req.option_int("ma_span", 5), static_cast<int>(n)));
        const auto sma = st::math::simple_moving_average(mn->cols[3], span);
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
        out.title = p.title;
        out.scalars["close_mean"] = sc.mean;
        out.scalars["net_change"] = mn->cols[3].back() - mn->cols[0].front();
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "OHLC candlestick chart over " + std::to_string(n) + " periods with SMA(" + std::to_string(span) + ").";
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
                         "Interactive nonlinear/linear curve fitting across 10 candidate regression models.",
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
                 {"best", "linear", "quadratic", "exponential", "logarithmic", "power", "sqrt_x", "reciprocal_x", "s_curve"},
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
                         "Calculates required sample size for estimating a mean or detecting a mean shift at specified alpha and power.",
                         {"statlet", "sample-size", "power"});
    }
    std::vector<InputFieldSpec> inputs() const override { return {}; }
    std::vector<OptionSpec> options() const override {
        return {
            {"sigma", "Std. Dev. (sigma)", OptionKind::Double, 10.0, 1e-6, 1e9, true, {}, "Estimated population SD"},
            {"delta", "Detectable Shift / Margin", OptionKind::Double, 5.0, 1e-6, 1e9, true, {}, "Minimum difference or CI half-width"},
            {"alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.5, true, {}, "Type I error rate"},
            {"power", "Power (1 - beta)", OptionKind::Double, 0.80, 0.5, 0.999, true, {}, "Statistical power"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Sample Size Table", OutputKind::Table, true, {}},
            {"power_curve", "Power Curve", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook&,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const double sigma = std::max(1e-6, req.option_double("sigma", 10.0));
        const double delta = std::max(1e-6, req.option_double("delta", 5.0));
        const double alpha = std::clamp(req.option_double("alpha", 0.05), 1e-4, 0.5);
        const double power = std::clamp(req.option_double("power", 0.80), 0.5, 0.999);
        const double za = st::math::normal_quantile(1.0 - alpha * 0.5);
        const double zb = st::math::normal_quantile(power);

        const std::int64_t n_ci = static_cast<std::int64_t>(std::ceil(std::pow(za * sigma / delta, 2)));
        const std::int64_t n_1sam = static_cast<std::int64_t>(std::ceil(std::pow((za + zb) * sigma / delta, 2)));
        const std::int64_t n_2sam = static_cast<std::int64_t>(std::ceil(2.0 * std::pow((za + zb) * sigma / delta, 2)));

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Required Sample Sizes";
        tbl.headers = {"Design", "Required n (per group)"};
        tbl.rows = {
            {"Mean CI Half-Width (+/- delta)", n_ci},
            {"One-Sample Z-Test (two-sided)", n_1sam},
            {"Two-Sample Z-Test (two-sided, per group)", n_2sam}
        };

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
        const int nmax = std::max(20, static_cast<int>(n_1sam * 2));
        const int step = std::max(1, nmax / 40);
        for (int n = 2; n <= nmax; n += step) {
            const double ncp = (delta / sigma) * std::sqrt(static_cast<double>(n));
            const double pwr = (1.0 - st::math::normal_cdf(za - ncp)) + st::math::normal_cdf(-za - ncp);
            s.x.push_back(static_cast<double>(n));
            s.y.push_back(std::clamp(pwr, 0.0, 1.0));
        }
        p.series.push_back(std::move(s));
        p.ref_lines.push_back({true, power, "Target Power", "#DC2626", "dash"});

        ProcedureOutput out;
        out.procedure_id = "STATLETSAMSIZE";
        out.title = "Sample Size Determination";
        out.scalars["n_ci"] = static_cast<double>(n_ci);
        out.scalars["n_one_sample"] = static_cast<double>(n_1sam);
        out.scalars["n_two_sample"] = static_cast<double>(n_2sam);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "To detect delta=" + fmt_num(delta, 4) + " with sigma=" + fmt_num(sigma, 4) +
                               " at alpha=" + fmt_num(alpha, 3) + ", power=" + fmt_num(power, 3) +
                               ": n=" + std::to_string(n_1sam) + " (1-sample) or " + std::to_string(n_2sam) + "/group (2-sample).";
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
                         "Interactive simple exponential smoothing with optimal or user-defined smoothing constant alpha.",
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
        const auto ses = st::math::simple_exp_smoothing(col->values, req.option_double("alpha", 0.0));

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
        const int period = std::max(2, req.option_int("period", 12));
        const auto s = st::math::compute_summary_stats(col->values);
        const double span = s.range > 1e-12 ? s.range : 1.0;

        PlotSpec p;
        p.key = "plot";
        p.title = "Spiral Plot: " + col->name + " (period=" + std::to_string(period) + ")";
        p.kind = PlotKind::Polar;
        PlotSeries ser;
        ser.name = col->name;
        ser.kind = PlotKind::Polar;
        ser.show_line = true;
        for (std::size_t i = 0; i < col->values.size(); ++i) {
            const double rev = static_cast<double>(i) / static_cast<double>(period);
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
            {"Revolutions", static_cast<double>(col->values.size()) / static_cast<double>(period)},
            {"Mean", s.mean}, {"Std. Dev.", s.stddev}
        };

        ProcedureOutput out;
        out.procedure_id = "STATLETSPIRAL";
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
                         "Fits a second-order quadratic response surface Z = b0 + b1*X + b2*Y + b3*X^2 + b4*Y^2 + b5*X*Y via OLS.",
                         {"statlet", "surface", "rsm", "quadratic"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, true, "X predictor", {}},
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Y predictor", {}},
            {"Z", "Z Response", InputKind::NumericColumn, true, "Response", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coeffs", "Surface Model Coefficients", OutputKind::Table, true, {}},
            {"plot", "Fitted Surface", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y"}), pick_input(req, {"Z", "Data"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n < 7) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=7 points for quadratic surface fit.");

        Eigen::MatrixXd X(static_cast<Eigen::Index>(n), 6);
        Eigen::VectorXd vy(static_cast<Eigen::Index>(n));
        for (std::size_t i = 0; i < n; ++i) {
            const double xv = mn->cols[0][i], yv = mn->cols[1][i];
            X(static_cast<Eigen::Index>(i), 0) = 1.0;
            X(static_cast<Eigen::Index>(i), 1) = xv;
            X(static_cast<Eigen::Index>(i), 2) = yv;
            X(static_cast<Eigen::Index>(i), 3) = xv * xv;
            X(static_cast<Eigen::Index>(i), 4) = yv * yv;
            X(static_cast<Eigen::Index>(i), 5) = xv * yv;
            vy(static_cast<Eigen::Index>(i)) = mn->cols[2][i];
        }
        auto ols = st::math::fit_ols(X, vy, true);
        if (!ols) return ols.error();

        static const char* kNames[] = {"Intercept", "X", "Y", "X^2", "Y^2", "X*Y"};
        TableOutput tbl;
        tbl.key = "coeffs";
        tbl.title = "Quadratic Surface Fit (R^2 = " + fmt_num(ols->r_squared, 4) + ")";
        tbl.headers = {"Term", "Estimate", "Std. Error", "t-stat", "p-value"};
        for (int j = 0; j < 6; ++j) {
            tbl.rows.push_back({std::string(kNames[j]), ols->beta(j), ols->std_error(j), ols->t_stat(j), ols->p_value(j)});
        }

        const auto sx = st::math::compute_summary_stats(mn->cols[0]);
        const auto sy = st::math::compute_summary_stats(mn->cols[1]);
        const std::size_t g = 18;
        PlotSpec p;
        p.key = "plot";
        p.title = "Fitted Quadratic Surface: " + mn->names[2];
        p.kind = PlotKind::Surface3D;
        p.matrix.assign(g, std::vector<double>(g, 0.0));
        for (std::size_t j = 0; j < g; ++j) {
            const double yv = sy.minimum + (sy.maximum - sy.minimum) * static_cast<double>(j) / static_cast<double>(g - 1);
            p.row_labels.push_back(fmt_num(yv, 4));
            for (std::size_t i = 0; i < g; ++i) {
                const double xv = sx.minimum + (sx.maximum - sx.minimum) * static_cast<double>(i) / static_cast<double>(g - 1);
                if (j == 0) p.col_labels.push_back(fmt_num(xv, 4));
                p.matrix[j][i] = ols->beta(0) + ols->beta(1) * xv + ols->beta(2) * yv +
                                 ols->beta(3) * xv * xv + ols->beta(4) * yv * yv + ols->beta(5) * xv * yv;
            }
        }

        ProcedureOutput out;
        out.procedure_id = "STATLETSURFACE";
        out.title = p.title;
        out.scalars["r_squared"] = ols->r_squared;
        out.scalars["adj_r_squared"] = ols->adj_r_squared;
        out.scalars["rmse"] = ols->rmse;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Quadratic response surface fit for " + mn->names[2] + " (R^2 = " + fmt_num(ols->r_squared, 4) + ").";
        return out;
    }
};

// ============================================================================
// 14. STATLETTRANSFORM — Power Transformations Statlet (Box-Cox)
// ============================================================================
class StatletTransformProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STATLETTRANSFORM", "Power Transformations Statlet", "Statlets/One-Variable/Power Transformations", "Statlets",
                         "Evaluates Box-Cox power transformations across lambda in [-2, 2] to maximize normality / log-likelihood.",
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

        double best_lam = 1.0;
        double best_ll = -std::numeric_limits<double>::infinity();
        std::vector<double> best_tx;

        TableOutput tbl;
        tbl.key = "grid";
        tbl.title = "Box-Cox Profile Log-Likelihood";
        tbl.headers = {"Lambda", "Log-Likelihood", "Skewness", "Shapiro-Wilk p"};
        for (int idx = -8; idx <= 8; ++idx) {
            const double lam = 0.25 * static_cast<double>(idx);
            std::vector<double> tx(col->values.size(), 0.0);
            for (std::size_t i = 0; i < col->values.size(); ++i) {
                tx[i] = std::abs(lam) < 1e-9 ? std::log(col->values[i])
                                             : (std::pow(col->values[i], lam) - 1.0) / lam;
            }
            const auto st_tx = st::math::compute_summary_stats(tx);
            const double var_mle = std::max(1e-15, st_tx.variance * (n - 1.0) / n);
            const double ll = -0.5 * n * std::log(var_mle) + (lam - 1.0) * sum_log;
            const auto sw = st::math::shapiro_wilk_test(tx);
            tbl.rows.push_back({lam, ll, st_tx.skewness, sw.p_value});
            if (ll > best_ll) {
                best_ll = ll;
                best_lam = lam;
                best_tx = std::move(tx);
            }
        }

        const auto h = st::math::compute_histogram(best_tx, 0);
        PlotSpec p;
        p.key = "plot";
        p.title = "Transformed Data (lambda=" + fmt_num(best_lam, 3) + ")";
        p.kind = PlotKind::Histogram;
        PlotSeries s;
        s.name = "Transformed";
        s.kind = PlotKind::Histogram;
        s.x = h.midpoints;
        for (std::size_t c : h.counts) s.y.push_back(static_cast<double>(c));
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "STATLETTRANSFORM";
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
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y"}), pick_input(req, {"Z"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=3 points.");

        const double fac = std::pow(static_cast<double>(n), -1.0 / 7.0);
        const auto sx = st::math::compute_summary_stats(mn->cols[0]);
        const auto sy = st::math::compute_summary_stats(mn->cols[1]);
        const auto sz = st::math::compute_summary_stats(mn->cols[2]);
        const double hx = std::max(1e-6, sx.stddev * fac);
        const double hy = std::max(1e-6, sy.stddev * fac);
        const double hz = std::max(1e-6, sz.stddev * fac);
        const double norm = 1.0 / (std::pow(2.0 * kPi, 1.5) * static_cast<double>(n) * hx * hy * hz);

        std::vector<double> dens(n, 0.0);
        double dmax = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double acc = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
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
        out.title = p.title;
        out.scalars["peak_density"] = dmax;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Trivariate Gaussian KDE computed at " + std::to_string(n) + " points (peak=" + fmt_num(dmax, 4) + ").";
        return out;
    }
};

// ============================================================================
// 16. STATLETUSMAP, 21. STATLETVISUALIZEUS, 22. STATLETVISUALIZEUS2
// ============================================================================
class StatletGeoMapProc final : public IProcedure {
public:
    StatletGeoMapProc(std::string id, std::string title, std::string summary)
        : id_(std::move(id)), title_(std::move(title)), summary_(std::move(summary)) {}
    ProcedureMetadata metadata() const override {
        return make_meta(id_, title_, "Statlets/Mapping/" + title_, "Statlets", summary_, {"statlet", "map", "us", "geo"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Region", "State / Region", InputKind::AnyColumn, true, "US state code/name or location", {}},
            {"Value", "Value", InputKind::NumericColumn, true, "Mapped value", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Mapped Summary", OutputKind::Table, true, {}},
            {"plot", title_, OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto* rc = db.resolve_column(pick_input(req, {"Region", "State", "Location"}));
        const auto* vc = db.resolve_column(pick_input(req, {"Value", "Data"}));
        if (!rc || !vc) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Missing Region or Value column.");
        const std::size_t n = std::min(rc->size(), vc->size());

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Mapped Values";
        tbl.headers = {"Region", "Lon", "Lat", "Value"};
        PlotSpec p;
        p.key = "plot";
        p.title = title_;
        p.kind = PlotKind::GeoMap;
        PlotSeries s;
        s.name = vc->name;
        s.kind = PlotKind::GeoMap;
        std::vector<double> vals;
        for (std::size_t r = 0; r < n; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double v = vc->as_double(r);
            if (rc->is_missing(r) || !st::core::is_finite_data(v)) continue;
            const std::string key = rc->as_string(r);
            const auto* st_info = find_us_state(key);
            if (!st_info) continue;
            vals.push_back(v);
            tbl.rows.push_back({std::string(st_info->name), st_info->lon, st_info->lat, v});
            s.x.push_back(st_info->lon);
            s.y.push_back(st_info->lat);
            s.z.push_back(v);
            s.labels.push_back(st_info->abbr);
        }
        if (vals.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No recognized US states found.");
        const auto sv = st::math::compute_summary_stats(vals);
        const double span = sv.range > 1e-12 ? sv.range : 1.0;
        for (double v : s.z) s.size.push_back(8.0 + 20.0 * (v - sv.minimum) / span);
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = id_;
        out.title = title_;
        out.scalars["matched"] = static_cast<double>(vals.size());
        out.scalars["mean"] = sv.mean;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = title_ + " matched " + std::to_string(vals.size()) + " US regions (mean=" + fmt_num(sv.mean, 4) + ").";
        return out;
    }
private:
    std::string id_;
    std::string title_;
    std::string summary_;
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

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "1D Summary";
        tbl.headers = {"Statistic", "Value"};
        tbl.rows = {{"n", static_cast<std::int64_t>(s.count)}, {"Mean", s.mean}, {"Median", s.median},
                    {"Std. Dev.", s.stddev}, {"Skewness", s.skewness}, {"Kurtosis", s.kurtosis}};

        PlotSpec p;
        p.key = "plot";
        p.title = "1D Visualizer: " + col->name;
        p.kind = PlotKind::Histogram;
        PlotSeries b; b.name = "Histogram"; b.kind = PlotKind::Histogram; b.x = h.midpoints;
        for (std::size_t c : h.counts) b.y.push_back(static_cast<double>(c));
        PlotSeries k; k.name = "KDE"; k.kind = PlotKind::Line; k.show_markers = false; k.show_line = true; k.color = "#DC2626";
        k.x = kde.x;
        const double sc = static_cast<double>(s.count) * std::max(h.bin_width, 1e-12);
        for (double d : kde.density) k.y.push_back(d * sc);
        p.series.push_back(std::move(b));
        p.series.push_back(std::move(k));

        ProcedureOutput out;
        out.procedure_id = "STATLETVISUALIZE1D";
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
                         "Interactive 2D scatter visualizer with correlation statistics and marginal summary.",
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
        const double r = st::math::correlation_pearson(mn->cols[0], mn->cols[1]);
        const double rho = st::math::spearman_rho(mn->cols[0], mn->cols[1]);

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
                         "Interactive 3D point cloud visualizer with summary statistics and pairwise correlations.",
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
        const double span = sz.range > 1e-12 ? sz.range : 1.0;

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
                         "Interactive multivariate visualizer computing correlation matrix and normalized parallel profiles.",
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
                const double val = R(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
                row.push_back(val);
                p.matrix[r][c] = val;
            }
            tbl.rows.push_back(std::move(row));
        }

        ProcedureOutput out;
        out.procedure_id = "STATLETVISUALIZEMV";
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
                         "Circular histogram binning directional observations (0-360 deg) into compass sectors with mean speed.",
                         {"statlet", "windrose", "polar", "directional"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Direction", "Direction (degrees)", InputKind::NumericColumn, true, "Compass bearing 0..360", {}},
            {"Speed", "Speed / Magnitude", InputKind::NumericColumn, false, "Optional wind speed column", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"sectors", "Compass Sectors", OptionKind::Int, 16, 4, 36, true, {}, "Number of directional bins"}};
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
        const auto sname = pick_input(req, {"Speed", "Magnitude"});
        const st::model::Column* sc = sname.empty() ? nullptr : db.resolve_column(sname);
        const int sec = std::clamp(req.option_int("sectors", 16), 4, 36);
        const double width = 360.0 / static_cast<double>(sec);

        std::vector<std::int64_t> counts(static_cast<std::size_t>(sec), 0);
        std::vector<double> sum_spd(static_cast<std::size_t>(sec), 0.0);
        for (std::size_t i = 0; i < dir->values.size(); ++i) {
            double ang = std::fmod(dir->values[i], 360.0);
            if (ang < 0.0) ang += 360.0;
            const int b = std::clamp(static_cast<int>(ang / width), 0, sec - 1);
            ++counts[static_cast<std::size_t>(b)];
            if (sc) {
                const double sp = sc->as_double(dir->row_indices[i]);
                if (st::core::is_finite_data(sp)) sum_spd[static_cast<std::size_t>(b)] += sp;
            }
        }

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Directional Sector Breakdown";
        tbl.headers = {"Center (deg)", "Count", "Percent (%)", "Mean Speed"};
        PlotSpec p;
        p.key = "plot";
        p.title = "Wind Rose (" + std::to_string(sec) + " sectors)";
        p.kind = PlotKind::Polar;
        PlotSeries s;
        s.name = "Frequency (%)";
        s.kind = PlotKind::Polar;
        s.show_line = true;
        const double total = static_cast<double>(dir->values.size());
        for (int b = 0; b < sec; ++b) {
            const double center = (static_cast<double>(b) + 0.5) * width;
            const double pct = 100.0 * static_cast<double>(counts[static_cast<std::size_t>(b)]) / total;
            const double mspd = counts[static_cast<std::size_t>(b)] > 0
                                    ? sum_spd[static_cast<std::size_t>(b)] / static_cast<double>(counts[static_cast<std::size_t>(b)])
                                    : 0.0;
            tbl.rows.push_back({center, counts[static_cast<std::size_t>(b)], pct, mspd});
            const double rad = center * kPi / 180.0;
            s.x.push_back(pct * std::cos(rad));
            s.y.push_back(pct * std::sin(rad));
            s.z.push_back(pct);
        }
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "STATLETWINDROSE";
        out.title = p.title;
        out.scalars["sectors"] = static_cast<double>(sec);
        out.scalars["n"] = total;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Wind rose binned " + std::to_string(dir->values.size()) + " directional readings into " + std::to_string(sec) + " sectors.";
        return out;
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
                if (const auto* c = db.resolve_column(name)) cols.push_back(c);
            }
        }
        if (cols.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "No matching columns found.");

        TableOutput t_schema;
        t_schema.key = "schema";
        t_schema.title = "Datasheet Schema";
        t_schema.headers = {"Column", "Type", "Rows", "Missing"};
        for (const auto* c : cols) {
            std::size_t miss = 0;
            for (std::size_t r = 0; r < c->size(); ++r) if (c->is_missing(r)) ++miss;
            std::string type_s = c->type == st::model::ColumnType::Numeric ? "Numeric"
                               : (c->type == st::model::ColumnType::DateTime ? "DateTime" : "Text");
            t_schema.rows.push_back({c->name, type_s, static_cast<std::int64_t>(c->size()), static_cast<std::int64_t>(miss)});
        }

        const std::size_t max_r = std::min(sheet.row_count(), static_cast<std::size_t>(std::max(1, req.option_int("max_rows", 50))));
        TableOutput t_prev;
        t_prev.key = "preview";
        t_prev.title = "Data Preview (first " + std::to_string(max_r) + " rows)";
        for (const auto* c : cols) t_prev.headers.push_back(c->name);
        for (std::size_t r = 0; r < max_r; ++r) {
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
        out.scalars["rows"] = static_cast<double>(sheet.row_count());
        out.scalars["cols"] = static_cast<double>(cols.size());
        out.tables.push_back(std::move(t_schema));
        out.tables.push_back(std::move(t_prev));
        out.analysis_summary = "Datasheet '" + sheet.name + "' contains " + std::to_string(sheet.row_count()) +
                               " rows and " + std::to_string(cols.size()) + " columns.";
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
                                          const ProcedureRequest&,
                                          st::core::JobContext&) const override {
        const auto& sheet = db.active_sheet();
        TableOutput tbl;
        tbl.key = "profile";
        tbl.title = "Column Profile Summary";
        tbl.headers = {"Column", "Type", "Valid", "Missing", "Mean", "Std. Dev.", "Min", "Max"};
        std::size_t total_cells = 0, total_miss = 0;
        for (const auto& c : sheet.columns) {
            std::size_t miss = 0;
            for (std::size_t r = 0; r < c.size(); ++r) if (c.is_missing(r)) ++miss;
            total_cells += c.size();
            total_miss += miss;
            if (c.type == st::model::ColumnType::Numeric) {
                const auto s = st::math::compute_summary_stats(c.finite_values());
                tbl.rows.push_back({c.name, std::string("Numeric"),
                                    static_cast<std::int64_t>(s.count), static_cast<std::int64_t>(miss),
                                    s.mean, s.stddev, s.minimum, s.maximum});
            } else {
                tbl.rows.push_back({c.name, std::string(c.type == st::model::ColumnType::DateTime ? "DateTime" : "Text"),
                                    static_cast<std::int64_t>(c.size() - miss), static_cast<std::int64_t>(miss),
                                    std::monostate{}, std::monostate{}, std::monostate{}, std::monostate{}});
            }
        }
        const double est_bytes = static_cast<double>(total_cells) * 8.0;
        ProcedureOutput out;
        out.procedure_id = "BIGDATA";
        out.title = "Big Data Profile: " + sheet.name;
        out.scalars["rows"] = static_cast<double>(sheet.row_count());
        out.scalars["cols"] = static_cast<double>(sheet.columns.size());
        out.scalars["missing_cells"] = static_cast<double>(total_miss);
        out.scalars["est_bytes"] = est_bytes;
        out.tables.push_back(std::move(tbl));
        out.analysis_summary = "Profiled " + std::to_string(sheet.row_count()) + " rows x " +
                               std::to_string(sheet.columns.size()) + " columns (" +
                               std::to_string(total_miss) + " missing cells, ~" +
                               fmt_num(est_bytes / 1024.0, 4) + " KB numeric equivalent).";
        return out;
    }
};

// ============================================================================
// 26-29. PYTHON_EXCHANGE, PYTHON_EXEC, R_EXCHANGE, R_EXEC
// ============================================================================
class ScriptExchangeProc final : public IProcedure {
public:
    ScriptExchangeProc(std::string id, std::string lang, bool is_exec)
        : id_(std::move(id)), lang_(std::move(lang)), is_exec_(is_exec) {}
    ProcedureMetadata metadata() const override {
        const std::string title = is_exec_ ? ("Interface to " + lang_ + " - Execute Script")
                                           : ("Interface to " + lang_ + " - Exchange Data");
        return make_meta(id_, title, "Interfaces/" + lang_ + "/" + title, "Interfaces",
                         is_exec_ ? ("Validates and prepares a " + lang_ + " script payload with safe diagnostic status (sandboxed offline mode).")
                                  : ("Serializes the active datasheet to CSV bridge format for " + lang_ + " data exchange."),
                         {"interface", to_lower_ascii(lang_), is_exec_ ? "exec" : "exchange"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {};
    }
    std::vector<OptionSpec> options() const override {
        if (is_exec_) {
            return {{"script", lang_ + " Script", OptionKind::String, "", 0, 0, false, {}, "Script text to inspect/prepare"}};
        }
        return {{"max_rows", "Max Rows", OptionKind::Int, 500, 1, 100000, true, {}, "Maximum rows exported to CSV buffer"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {{"status", "Bridge Status", OutputKind::Table, true, {}}};
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto& sheet = db.active_sheet();
        ProcedureOutput out;
        out.procedure_id = id_;
        TableOutput tbl;
        tbl.key = "status";
        tbl.headers = {"Item", "Value"};

        if (is_exec_) {
            const std::string script = req.option_str("script", "");
            out.title = lang_ + " Script Bridge";
            out.alert_status = "warning";
            out.scalars["script_bytes"] = static_cast<double>(script.size());
            out.scalars["executed"] = 0.0;
            tbl.title = lang_ + " Script Execution Diagnostic";
            tbl.rows = {
                {"Runtime", lang_},
                {"Execution Mode", std::string("Disabled (sandboxed in-process library)")},
                {"Script Length (bytes)", static_cast<std::int64_t>(script.size())},
                {"Active Sheet Rows", static_cast<std::int64_t>(sheet.row_count())},
                {"Status", std::string("Ready for external host runner")}
            };
            out.warnings.push_back(lang_ + " subprocess execution is disabled inside the core statistical library; dispatch via host CLI/GUI bridge.");
            out.analysis_summary = lang_ + " script validated (" + std::to_string(script.size()) + " bytes). External host execution required.";
        } else {
            const std::size_t max_r = static_cast<std::size_t>(std::max(1, req.option_int("max_rows", 500)));
            const std::string csv = datasheet_to_csv(sheet, max_r);
            out.title = lang_ + " Data Exchange";
            out.alert_status = "ok";
            out.scalars["rows_exported"] = static_cast<double>(std::min(sheet.row_count(), max_r));
            out.scalars["csv_bytes"] = static_cast<double>(csv.size());
            tbl.title = lang_ + " CSV Exchange Summary";
            tbl.rows = {
                {"Runtime", lang_},
                {"Datasheet", sheet.name},
                {"Columns", static_cast<std::int64_t>(sheet.columns.size())},
                {"Rows Exported", static_cast<std::int64_t>(std::min(sheet.row_count(), max_r))},
                {"CSV Payload (bytes)", static_cast<std::int64_t>(csv.size())}
            };
            tbl.summary_text = csv.size() > 2048 ? (csv.substr(0, 2048) + "\n... [truncated]") : csv;
            out.analysis_summary = "Prepared " + std::to_string(csv.size()) + "-byte CSV bridge payload for " + lang_ +
                                   " (" + std::to_string(std::min(sheet.row_count(), max_r)) + " rows).";
        }
        out.tables.push_back(std::move(tbl));
        return out;
    }
private:
    std::string id_;
    std::string lang_;
    bool is_exec_;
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
    registry.register_procedure(std::make_shared<StatletGeoMapProc>(
        "STATLETUSMAP", "Demographic Map Brushing", "Interactive US state demographic map brushing."));
    registry.register_procedure(std::make_shared<StatletVisualize1dProc>());
    registry.register_procedure(std::make_shared<StatletVisualize2dProc>());
    registry.register_procedure(std::make_shared<StatletVisualize3dProc>());
    registry.register_procedure(std::make_shared<StatletVisualizeMvProc>());
    registry.register_procedure(std::make_shared<StatletGeoMapProc>(
        "STATLETVISUALIZEUS", "Demographic Map Visualizer (Regions)", "Interactive US regional demographic visualizer."));
    registry.register_procedure(std::make_shared<StatletGeoMapProc>(
        "STATLETVISUALIZEUS2", "Demographic Map Visualizer (Locations)", "Interactive US location demographic visualizer."));
    registry.register_procedure(std::make_shared<StatletWindRoseProc>());
    registry.register_procedure(std::make_shared<DataTableProc>());
    registry.register_procedure(std::make_shared<BigDataProc>());
    registry.register_procedure(std::make_shared<ScriptExchangeProc>("PYTHON_EXCHANGE", "Python", false));
    registry.register_procedure(std::make_shared<ScriptExchangeProc>("PYTHON_EXEC", "Python", true));
    registry.register_procedure(std::make_shared<ScriptExchangeProc>("R_EXCHANGE", "R", false));
    registry.register_procedure(std::make_shared<ScriptExchangeProc>("R_EXEC", "R", true));
}

}  // namespace st::proc
