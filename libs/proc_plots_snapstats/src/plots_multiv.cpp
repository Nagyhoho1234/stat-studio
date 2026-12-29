#include "plots_helpers.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/linalg.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace st::proc {
namespace {

using namespace st::engine;
using namespace st::proc::ps;

// Helper to normalize matrix columns into [0, 1].
std::vector<std::vector<double>> normalize_cols_01(const std::vector<std::vector<double>>& cols) {
    std::vector<std::vector<double>> out(cols.size());
    for (std::size_t j = 0; j < cols.size(); ++j) {
        const auto s = st::math::compute_summary_stats(cols[j]);
        const bool varies = !is_constant(cols[j]);
        out[j].reserve(cols[j].size());
        for (double v : cols[j]) out[j].push_back(varies ? std::clamp((v - s.minimum) / s.range, 0.0, 1.0) : 0.5);
    }
    return out;
}

OptionSpec max_cases_option(int fallback, int hi) {
    return {"max_cases", "Maximum Cases Drawn", OptionKind::Int, fallback, 1, static_cast<double>(hi), true, {},
            "Only the first cases are drawn when the data have more"};
}

void note_limit(ProcedureOutput& out, std::size_t shown, std::size_t n, const std::string& what) {
    if (shown < n) {
        out.warnings.push_back("Only the first " + std::to_string(shown) + " of " + std::to_string(n) + " " + what +
                               " are drawn; raise 'max_cases' to see more.");
    }
}

// ============================================================================
// 1. CHERNOFF — Chernoff Faces
// ============================================================================
class ChernoffProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("CHERNOFF", "Chernoff Faces", "Plot/Multivariate/Chernoff Faces", "Plot",
                         "Maps multivariate observations to the features of Chernoff faces.",
                         {"chernoff", "glyph", "multivariate"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Variables", InputKind::NumericColumnList, true, "Multivariate columns", {}},
            {"Labels", "Case Labels", InputKind::AnyColumn, false, "Optional observation labels", {}}
        };
    }
    std::vector<OptionSpec> options() const override { return {max_cases_option(20, 100)}; }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"features", "Facial Feature Mapping", OutputKind::Table, true, {}},
            {"plot", "Chernoff Faces", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, pick_input_list(req, {"Data", "Columns", "Variables"}));
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        const std::size_t k = mn->cols.size();
        if (n == 0 || k == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No data.");

        static const char* kFeatures[] = {
            "Face Height", "Face Width", "Mouth Smile", "Mouth Width", "Eye Size",
            "Eye Spacing", "Eyebrow Slant", "Nose Length", "Pupil Size", "Ear Size"
        };
        const auto norm = normalize_cols_01(mn->cols);
        const auto lc_r = resolve_optional(db, req, {"Labels"});
        if (!lc_r) return lc_r.error();
        const st::model::Column* lc = *lc_r;

        const auto limit_r = bounded_int(req, "max_cases", 20, 1, 100);
        if (!limit_r) return limit_r.error();
        const std::size_t shown = std::min(n, static_cast<std::size_t>(*limit_r));

        TableOutput tbl;
        tbl.key = "features";
        tbl.title = "Normalized Chernoff Feature Assignments ([0, 1])";
        tbl.headers.push_back("Case");
        for (std::size_t j = 0; j < std::min<std::size_t>(k, 10); ++j) {
            tbl.headers.push_back(mn->names[j] + " [" + kFeatures[j] + "]");
        }
        for (std::size_t i = 0; i < shown; ++i) {
            std::vector<CellValue> row;
            row.push_back(lc ? lc->as_string(mn->row_indices[i]) : ("Case " + std::to_string(i + 1)));
            for (std::size_t j = 0; j < std::min<std::size_t>(k, 10); ++j) row.push_back(norm[j][i]);
            tbl.rows.push_back(std::move(row));
        }

        PlotSpec p;
        p.key = "plot";
        p.title = "Chernoff Faces";
        p.kind = PlotKind::Diagram;
        p.show_legend = false;
        PlotSeries names;
        names.name = "Cases";
        names.kind = PlotKind::Scatter;
        names.show_markers = false;
        const auto per_row = static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(shown))));
        for (std::size_t i = 0; i < shown; ++i) {
            // Features without a variable stay at the middle of their range.
            std::array<double, 10> f;
            f.fill(0.5);
            for (std::size_t j = 0; j < std::min<std::size_t>(k, 10); ++j) f[j] = norm[j][i];
            const double cx = 3.0 * static_cast<double>(i % per_row);
            const double cy = -3.2 * static_cast<double>(i / per_row);
            draw_face(p, cx, cy, f, palette_color(0));
            names.x.push_back(cx);
            names.y.push_back(cy - 1.5);
            names.labels.push_back(lc ? lc->as_string(mn->row_indices[i]) : ("Case " + std::to_string(i + 1)));
        }
        p.series.push_back(std::move(names));

        ProcedureOutput out;
        out.procedure_id = "CHERNOFF";
        note_dropped(out, mn->dropped_rows);
        note_limit(out, shown, n, "cases");
        if (k > 10) out.warnings.push_back("A face has 10 features; variables after the 10th are not shown.");
        out.title = "Chernoff Faces";
        out.scalars["n_cases"] = static_cast<double>(n);
        out.scalars["n_vars"] = static_cast<double>(k);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Chernoff faces mapped " + std::to_string(k) + " variable(s) across " + std::to_string(n) + " case(s).";
        return out;
    }

private:
    static void stroke(PlotSpec& p, std::vector<double> x, std::vector<double> y, const char* color) {
        PlotSeries s;
        s.kind = PlotKind::Line;
        s.show_line = true;
        s.show_markers = false;
        s.color = color;
        s.line_width = 1.5;
        s.x = std::move(x);
        s.y = std::move(y);
        p.series.push_back(std::move(s));
    }
    static void ellipse(PlotSpec& p, double cx, double cy, double rx, double ry, const char* color) {
        std::vector<double> x, y;
        for (int a = 0; a <= 32; ++a) {
            const double t = 2.0 * kPi * a / 32.0;
            x.push_back(cx + rx * std::cos(t));
            y.push_back(cy + ry * std::sin(t));
        }
        stroke(p, std::move(x), std::move(y), color);
    }
    // f holds the features in kFeatures order, each in [0, 1].
    static void draw_face(PlotSpec& p, double cx, double cy, const std::array<double, 10>& f, const char* color) {
        const double h = 0.8 + 0.45 * f[0], w = 0.65 + 0.4 * f[1];
        ellipse(p, cx, cy, w, h, color);
        std::vector<double> mx, my;
        const double mw = w * (0.2 + 0.4 * f[3]), bend = 0.5 * (f[2] - 0.5);
        for (int a = -8; a <= 8; ++a) {
            const double t = a / 8.0;
            mx.push_back(cx + mw * t);
            my.push_back(cy - 0.5 * h + bend * (t * t - 0.5));
        }
        stroke(p, std::move(mx), std::move(my), color);
        const double er = 0.07 + 0.1 * f[4], ex = w * (0.3 + 0.2 * f[5]), ey = cy + 0.25 * h;
        const double slant = 0.2 * (f[6] - 0.5), nose = 0.12 + 0.3 * f[7], ear = 0.06 + 0.16 * f[9];
        for (const double side : {-1.0, 1.0}) {
            ellipse(p, cx + side * ex, ey, er, er, color);
            ellipse(p, cx + side * ex, ey, er * (0.15 + 0.6 * f[8]), er * (0.15 + 0.6 * f[8]), color);
            stroke(p, {cx + side * (ex - 0.15), cx + side * (ex + 0.15)}, {ey + 0.27 - slant, ey + 0.27 + slant}, color);
            ellipse(p, cx + side * (w + ear), cy, ear, 1.4 * ear, color);
        }
        stroke(p, {cx, cx - 0.08, cx + 0.08}, {cy + 0.1 * h, cy + 0.1 * h - nose, cy + 0.1 * h - nose}, color);
    }
};

// ============================================================================
// 2. FACTORMEANS — Factor Means Plot
// ============================================================================
class FactorMeansProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("FACTORMEANS", "Factor Means Plot", "Plot/Exploratory Plots/Factor Means Plot", "Plot",
                         "Displays level means and standard error intervals across one or more grouping factors.",
                         {"means", "factor", "anova", "interaction"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Response", "Response Variable", InputKind::NumericColumn, true, "Numeric response", {}},
            {"Factors", "Factor Columns", InputKind::AnyColumnList, true, "One or more factor columns", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Factor Level Means", OutputKind::Table, true, {}},
            {"plot", "Factor Means Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto resp_name = pick_input(req, {"Response", "Data", "Y"});
        const auto factors = pick_input_list(req, {"Factors", "Group", "Groups"});
        if (factors.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Specify at least one factor column.");

        auto grand_col = get_numeric_col(db, req, resp_name);
        if (!grand_col) return grand_col.error();
        const auto gs = st::math::compute_summary_stats(grand_col->values);

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Factor Level Means Summary";
        tbl.headers = {"Factor", "Level", "n", "Mean", "Std. Dev.", "Std. Error"};

        PlotSpec p;
        p.key = "plot";
        p.title = "Factor Means Plot: " + grand_col->name;
        p.kind = PlotKind::ErrorBar;
        p.x_label = "Factor / Level";
        p.y_label = grand_col->name;
        p.ref_lines.push_back({true, gs.mean, "Grand Mean", "#DC2626", "dash"});

        std::vector<std::string> notes;
        double xpos = 1.0;
        for (std::size_t fi = 0; fi < factors.size(); ++fi) {
            auto gd = get_grouped_numeric(db, req, resp_name, factors[fi]);
            if (!gd) return gd.error();
            if (gd->missing_count > 0) {
                notes.push_back(std::to_string(gd->missing_count) + " row(s) with missing values ignored for factor '" + gd->group_name + "'.");
            }
            PlotSeries s;
            s.name = gd->group_name;
            s.kind = PlotKind::ErrorBar;
            s.show_line = true;
            s.color = palette_color(fi);
            for (const auto& lv : gd->order) {
                const auto st_lv = st::math::compute_summary_stats(gd->groups.at(lv));
                tbl.rows.push_back({gd->group_name, lv, static_cast<std::int64_t>(st_lv.count),
                                    st_lv.mean, st_lv.count > 1 ? st_lv.stddev : kNaN,
                                    st_lv.count > 1 ? st_lv.std_error : kNaN});
                s.x.push_back(xpos);
                s.y.push_back(st_lv.mean);
                s.lower.push_back(st_lv.mean - st_lv.std_error);
                s.upper.push_back(st_lv.mean + st_lv.std_error);
                s.labels.push_back(gd->group_name + "=" + lv);
                xpos += 1.0;
            }
            p.series.push_back(std::move(s));
            xpos += 0.5;
        }

        ProcedureOutput out;
        out.procedure_id = "FACTORMEANS";
        out.warnings = std::move(notes);
        out.title = p.title;
        out.scalars["grand_mean"] = gs.mean;
        out.scalars["n_factors"] = static_cast<double>(factors.size());
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Factor means plot for " + grand_col->name + " across " + std::to_string(factors.size()) + " factor(s).";
        return out;
    }
};

// ============================================================================
// 3. MULTIVARI — Multi-Vari Chart
// ============================================================================
class MultiVariProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MULTIVARI", "Multi-Vari Chart", "Plot/Quality/Multi-Vari Chart", "Plot",
                         "Compares variation within groups (min, mean, max) with variation between group means.",
                         {"multivari", "variation", "quality"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Response", InputKind::NumericColumn, true, "Measured response", {}},
            {"Group", "Primary Factor", InputKind::AnyColumn, true, "Primary grouping factor", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Group Variation Summary", OutputKind::Table, true, {}},
            {"plot", "Multi-Vari Chart", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto gd = get_grouped_numeric(db, req, pick_input(req, {"Data", "Response", "Y"}),
                                      pick_input(req, {"Group", "Factor", "Factor1"}));
        if (!gd) return gd.error();

        std::vector<std::vector<double>> grp_vecs;
        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Within- and Between-Group Variation";
        tbl.headers = {"Group", "n", "Min", "Mean", "Max", "Range", "Std. Dev."};

        PlotSpec p;
        p.key = "plot";
        p.title = "Multi-Vari Chart: " + gd->data_name + " by " + gd->group_name;
        p.kind = PlotKind::ErrorBar;
        p.x_label = gd->group_name;
        p.y_label = gd->data_name;
        PlotSeries range_s;
        range_s.name = "Min-Mean-Max";
        range_s.kind = PlotKind::ErrorBar;
        range_s.show_line = true;
        range_s.color = palette_color(0);

        for (std::size_t i = 0; i < gd->order.size(); ++i) {
            const auto& v = gd->groups.at(gd->order[i]);
            grp_vecs.push_back(v);
            const auto s = st::math::compute_summary_stats(v);
            tbl.rows.push_back({gd->order[i], static_cast<std::int64_t>(s.count),
                                s.minimum, s.mean, s.maximum, s.range, s.count > 1 ? s.stddev : kNaN});
            range_s.x.push_back(static_cast<double>(i + 1));
            range_s.y.push_back(s.mean);
            range_s.lower.push_back(s.minimum);
            range_s.upper.push_back(s.maximum);
            range_s.labels.push_back(gd->order[i]);
        }
        const auto anova = compute_one_way_anova(grp_vecs);
        p.series.push_back(std::move(range_s));

        ProcedureOutput out;
        out.procedure_id = "MULTIVARI";
        note_dropped(out, gd->missing_count);
        if (std::isnan(anova.f_stat)) out.warnings.push_back("The F test is not computable for these groups.");
        out.title = p.title;
        out.scalars["f_stat"] = anova.f_stat;
        out.scalars["p_value"] = anova.p_value;
        out.scalars["n_groups"] = static_cast<double>(gd->order.size());
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Multi-Vari chart across " + std::to_string(gd->order.size()) +
                               " groups (ANOVA F = " + fmt_num(anova.f_stat, 4) +
                               ", p = " + fmt_num(anova.p_value, 4) + ").";
        return out;
    }
};

// ============================================================================
// 4. PARALLELCOORDS — Parallel Coordinates Plot
// ============================================================================
class ParallelCoordsProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("PARALLELCOORDS", "Parallel Coordinates Plot", "Plot/Multivariate/Parallel Coordinates Plot", "Plot",
                         "Visualizes high-dimensional observations as polylines across normalized parallel axes.",
                         {"parallel", "multivariate", "profile"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Variables", InputKind::NumericColumnList, true, "Two or more numeric columns", {}},
            {"Group", "Color Group", InputKind::AnyColumn, false, "Optional grouping column", {}}
        };
    }
    std::vector<OptionSpec> options() const override { return {max_cases_option(150, 5000)}; }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Axis Scale Summary", OutputKind::Table, true, {}},
            {"plot", "Parallel Coordinates", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, pick_input_list(req, {"Data", "Columns", "Variables"}));
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        const std::size_t k = mn->cols.size();
        if (k < 2 || n == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=2 variables and >=1 row.");
        const auto norm = normalize_cols_01(mn->cols);

        const auto limit_r = bounded_int(req, "max_cases", 150, 1, 5000);
        if (!limit_r) return limit_r.error();
        const std::size_t shown = std::min(n, static_cast<std::size_t>(*limit_r));

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Axis Ranges (Normalized to [0, 1])";
        tbl.headers = {"Variable", "Min", "Mean", "Max", "Std. Dev."};
        for (std::size_t j = 0; j < k; ++j) {
            const auto s = st::math::compute_summary_stats(mn->cols[j]);
            tbl.rows.push_back({mn->names[j], s.minimum, s.mean, s.maximum, s.stddev});
        }

        PlotSpec p;
        p.key = "plot";
        p.title = "Parallel Coordinates Plot";
        p.kind = PlotKind::ParallelCoords;
        p.col_labels = mn->names;
        p.x_label = "Variable";
        p.y_label = "Normalized Value [0, 1]";

        const auto gc_r = resolve_optional(db, req, {"Group", "Color"});
        if (!gc_r) return gc_r.error();
        const st::model::Column* gc = *gc_r;
        std::map<std::string, std::size_t> gcolor;
        for (std::size_t i = 0; i < shown; ++i) {
            PlotSeries s;
            std::string grp = gc ? gc->as_string(mn->row_indices[i]) : ("Obs " + std::to_string(i + 1));
            gcolor.try_emplace(grp, gcolor.size());
            s.name = grp;
            s.kind = PlotKind::ParallelCoords;
            s.show_line = true;
            s.show_markers = true;
            s.color = palette_color(gcolor[grp]);
            for (std::size_t j = 0; j < k; ++j) {
                s.x.push_back(static_cast<double>(j));
                s.y.push_back(norm[j][i]);
                s.labels.push_back(mn->names[j]);
            }
            p.series.push_back(std::move(s));
        }

        ProcedureOutput out;
        out.procedure_id = "PARALLELCOORDS";
        note_dropped(out, mn->dropped_rows);
        note_limit(out, shown, n, "observations");
        out.title = p.title;
        out.scalars["n_obs"] = static_cast<double>(n);
        out.scalars["n_vars"] = static_cast<double>(k);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Parallel coordinates plot of " + std::to_string(k) + " variables across " + std::to_string(n) + " observations.";
        return out;
    }
};

// ============================================================================
// 5. POLARPLOT — Polar Coordinates Plot
// ============================================================================
class PolarPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("POLARPLOT", "Polar Coordinates Plot", "Plot/Specialized/Polar Coordinates Plot", "Plot",
                         "Plots points and curves specified in polar coordinates (radius r, angle theta).",
                         {"polar", "angle", "radius"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Radius", "Radius (r)", InputKind::NumericColumn, true, "Radial distance", {}},
            {"Angle", "Angle (theta)", InputKind::NumericColumn, true, "Angle in degrees or radians", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"degrees", "Angles in Degrees", OptionKind::Bool, true, 0, 0, false, {}, "Convert theta from degrees to radians"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Polar Summary", OutputKind::Table, true, {}},
            {"plot", "Polar Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"Radius", "R", "Data"}), pick_input(req, {"Angle", "Theta", "X"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No polar points.");
        const bool deg = req.option_bool("degrees", true);
        const auto sr = st::math::compute_summary_stats(mn->cols[0]);

        PlotSpec p;
        p.key = "plot";
        p.title = "Polar Coordinates Plot";
        p.kind = PlotKind::Polar;
        p.x_label = "X = r cos(theta)";
        p.y_label = "Y = r sin(theta)";
        PlotSeries s;
        s.name = mn->names[0];
        s.kind = PlotKind::Polar;
        s.show_line = true;
        s.color = palette_color(0);
        for (std::size_t i = 0; i < n; ++i) {
            const double r = mn->cols[0][i];
            const double th = deg ? (mn->cols[1][i] * kPi / 180.0) : mn->cols[1][i];
            s.x.push_back(r * std::cos(th));
            s.y.push_back(r * std::sin(th));
            s.z.push_back(r);
        }
        p.series.push_back(std::move(s));

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Polar Summary";
        tbl.headers = {"Metric", "Value"};
        tbl.rows = {
            {"Points", static_cast<std::int64_t>(n)},
            {"Mean Radius", sr.mean}, {"Max Radius", sr.maximum}, {"Min Radius", sr.minimum}
        };

        ProcedureOutput out;
        out.procedure_id = "POLARPLOT";
        note_dropped(out, mn->dropped_rows);
        out.title = p.title;
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["mean_radius"] = sr.mean;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Polar coordinates plot of " + std::to_string(n) + " points (mean radius = " + fmt_num(sr.mean, 4) + ").";
        return out;
    }
};

// ============================================================================
// 6. RADARPLOT — Radar-Spider Plot
// ============================================================================
class RadarPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("RADARPLOT", "Radar-Spider Plot", "Plot/Multivariate/Radar-Spider Plot", "Plot",
                         "Multi-axis radar/spider chart comparing multivariate profiles across variables.",
                         {"radar", "spider", "profile"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Variables", InputKind::NumericColumnList, true, "Two or more numeric columns", {}},
            {"Labels", "Profile Labels", InputKind::AnyColumn, false, "Optional observation labels", {}}
        };
    }
    std::vector<OptionSpec> options() const override { return {max_cases_option(10, 100)}; }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Profile Means", OutputKind::Table, true, {}},
            {"plot", "Radar Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, pick_input_list(req, {"Data", "Columns", "Variables"}));
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        const std::size_t k = mn->cols.size();
        if (k < 2 || n == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=2 axes and >=1 row.");

        const auto lc_r = resolve_optional(db, req, {"Labels"});
        if (!lc_r) return lc_r.error();
        const st::model::Column* lc = *lc_r;

        const auto limit_r = bounded_int(req, "max_cases", 10, 1, 100);
        if (!limit_r) return limit_r.error();
        const std::size_t shown = std::min(n, static_cast<std::size_t>(*limit_r));

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Axis Summary";
        tbl.headers = {"Axis", "Min", "Mean", "Max"};
        for (std::size_t j = 0; j < k; ++j) {
            const auto s = st::math::compute_summary_stats(mn->cols[j]);
            tbl.rows.push_back({mn->names[j], s.minimum, s.mean, s.maximum});
        }

        const auto norm = normalize_cols_01(mn->cols);
        PlotSpec p;
        p.key = "plot";
        p.title = "Radar-Spider Plot";
        p.kind = PlotKind::Radar;
        p.col_labels = mn->names;
        for (std::size_t i = 0; i < shown; ++i) {
            PlotSeries s;
            s.name = lc ? lc->as_string(mn->row_indices[i]) : ("Row " + std::to_string(i + 1));
            s.kind = PlotKind::Radar;
            s.show_line = true;
            s.color = palette_color(i);
            for (std::size_t j = 0; j < k; ++j) {
                s.x.push_back(static_cast<double>(j));
                s.y.push_back(norm[j][i]);
                s.labels.push_back(mn->names[j]);
            }
            p.series.push_back(std::move(s));
        }

        ProcedureOutput out;
        out.procedure_id = "RADARPLOT";
        note_dropped(out, mn->dropped_rows);
        note_limit(out, shown, n, "profiles");
        out.title = p.title;
        out.scalars["n_axes"] = static_cast<double>(k);
        out.scalars["n_profiles"] = static_cast<double>(n);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Radar-spider plot comparing profiles across " + std::to_string(k) + " variables.";
        return out;
    }
};

// ============================================================================
// 7. SPHERICALPLOT — Spherical Coordinates Plot
// ============================================================================
class SphericalPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SPHERICALPLOT", "Spherical Coordinates Plot", "Plot/Specialized/Spherical Coordinates Plot", "Plot",
                         "Converts (r, azimuth, elevation) spherical coordinates into 3D Cartesian coordinates.",
                         {"spherical", "3d", "azimuth"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Radius", "Radius (r)", InputKind::NumericColumn, true, "Radial distance", {}},
            {"Azimuth", "Azimuth (theta)", InputKind::NumericColumn, true, "Azimuth angle (degrees)", {}},
            {"Elevation", "Elevation (phi)", InputKind::NumericColumn, true, "Elevation angle (degrees)", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Cartesian Projection", OutputKind::Table, true, {}},
            {"plot", "Spherical Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"Radius", "R"}),
                                              pick_input(req, {"Azimuth", "Theta"}),
                                              pick_input(req, {"Elevation", "Phi"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No spherical data.");

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Spherical to Cartesian Conversion";
        tbl.headers = {"r", "Azimuth", "Elevation", "X", "Y", "Z"};
        PlotSpec p;
        p.key = "plot";
        p.title = "Spherical Coordinates Plot";
        p.kind = PlotKind::Bubble;
        p.x_label = "X";
        p.y_label = "Y";
        p.z_label = "Z";
        PlotSeries s;
        s.name = "Spherical Points";
        s.kind = PlotKind::Bubble;
        s.color = palette_color(0);
        for (std::size_t i = 0; i < n; ++i) {
            const double r = mn->cols[0][i];
            const double az = mn->cols[1][i] * kPi / 180.0;
            const double el = mn->cols[2][i] * kPi / 180.0;
            const double x = r * std::cos(el) * std::cos(az);
            const double y = r * std::cos(el) * std::sin(az);
            const double z = r * std::sin(el);
            tbl.rows.push_back({r, mn->cols[1][i], mn->cols[2][i], x, y, z});
            s.x.push_back(x);
            s.y.push_back(y);
            s.z.push_back(z);
            s.size.push_back(7.0);
        }
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "SPHERICALPLOT";
        note_dropped(out, mn->dropped_rows);
        out.title = p.title;
        out.scalars["n"] = static_cast<double>(n);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Spherical coordinates plot of " + std::to_string(n) + " points projected to 3D Cartesian space.";
        return out;
    }
};

// ============================================================================
// 8. STARGLYPHS — Star Glyphs and Sunray Plots
// ============================================================================
class StarGlyphsProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("STARGLYPHS", "Star Glyphs and Sunray Plots", "Plot/Multivariate/Star Glyphs and Sunray Plots", "Plot",
                         "Generates normalized star glyphs / sunrays representing each observation across multiple variables.",
                         {"starglyph", "sunray", "multivariate"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Variables", InputKind::NumericColumnList, true, "Two or more numeric columns", {}},
            {"Labels", "Case Labels", InputKind::AnyColumn, false, "Optional observation labels", {}}
        };
    }
    std::vector<OptionSpec> options() const override { return {max_cases_option(16, 100)}; }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Normalized Glyph Radii", OutputKind::Table, true, {}},
            {"plot", "Star Glyphs", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, pick_input_list(req, {"Data", "Columns", "Variables"}));
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        const std::size_t k = mn->cols.size();
        if (k < 2 || n == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=2 variables.");
        const auto norm = normalize_cols_01(mn->cols);
        const auto lc_r = resolve_optional(db, req, {"Labels"});
        if (!lc_r) return lc_r.error();
        const st::model::Column* lc = *lc_r;

        const auto limit_r = bounded_int(req, "max_cases", 16, 1, 100);
        if (!limit_r) return limit_r.error();
        const std::size_t shown = std::min(n, static_cast<std::size_t>(*limit_r));

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Star Glyph Normalized Radii";
        tbl.headers.push_back("Case");
        for (const auto& name : mn->names) tbl.headers.push_back(name);
        PlotSpec p;
        p.key = "plot";
        p.title = "Star Glyphs and Sunray Plot";
        p.kind = PlotKind::Radar;
        p.col_labels = mn->names;
        for (std::size_t i = 0; i < shown; ++i) {
            std::vector<CellValue> row;
            std::string lbl = lc ? lc->as_string(mn->row_indices[i]) : ("Case " + std::to_string(i + 1));
            row.push_back(lbl);
            PlotSeries s;
            s.name = lbl;
            s.kind = PlotKind::Radar;
            s.show_line = true;
            s.color = palette_color(i);
            for (std::size_t j = 0; j < k; ++j) {
                row.push_back(norm[j][i]);
                s.x.push_back(static_cast<double>(j));
                s.y.push_back(norm[j][i]);
                s.labels.push_back(mn->names[j]);
            }
            tbl.rows.push_back(std::move(row));
            p.series.push_back(std::move(s));
        }

        ProcedureOutput out;
        out.procedure_id = "STARGLYPHS";
        note_dropped(out, mn->dropped_rows);
        note_limit(out, shown, n, "cases");
        out.title = p.title;
        out.scalars["n_cases"] = static_cast<double>(n);
        out.scalars["n_vars"] = static_cast<double>(k);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Star glyphs generated for " + std::to_string(n) + " observations across " + std::to_string(k) + " axes.";
        return out;
    }
};

// ============================================================================
// 9. TERNARYPLOT — Ternary Plot
// ============================================================================
class TernaryPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("TERNARYPLOT", "Ternary Plot", "Plot/Specialized/Ternary Plot", "Plot",
                         "Simplex triangle plot for three-component compositional/mixture proportions.",
                         {"ternary", "mixture", "simplex"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"A", "Component A", InputKind::NumericColumn, true, "First component", {}},
            {"B", "Component B", InputKind::NumericColumn, true, "Second component", {}},
            {"C", "Component C", InputKind::NumericColumn, true, "Third component", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Normalized Proportions", OutputKind::Table, true, {}},
            {"plot", "Ternary Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"A", "X"}), pick_input(req, {"B", "Y"}), pick_input(req, {"C", "Z"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No ternary points.");

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Ternary Proportions & Triangle Coordinates";
        tbl.headers = {mn->names[0] + " (%)", mn->names[1] + " (%)", mn->names[2] + " (%)", "Tx", "Ty"};
        PlotSpec p;
        p.key = "plot";
        p.title = "Ternary Plot";
        p.kind = PlotKind::Ternary;
        p.x_label = mn->names[1];
        p.y_label = mn->names[2];
        p.col_labels = mn->names;
        PlotSeries s;
        s.name = "Compositions";
        s.kind = PlotKind::Ternary;
        s.color = palette_color(0);
        std::size_t zero_rows = 0;
        const double h = std::sqrt(3.0) * 0.5;
        for (std::size_t i = 0; i < n; ++i) {
            const double sum = mn->cols[0][i] + mn->cols[1][i] + mn->cols[2][i];
            if (std::min({mn->cols[0][i], mn->cols[1][i], mn->cols[2][i]}) < 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Mixture components must not be negative (row " + std::to_string(mn->row_indices[i] + 1) + ").");
            }
            if (sum <= 0.0) {
                ++zero_rows;
                continue;
            }
            const double a = mn->cols[0][i] / sum;
            const double b = mn->cols[1][i] / sum;
            const double c = mn->cols[2][i] / sum;
            const double tx = b + 0.5 * c;
            const double ty = h * c;
            tbl.rows.push_back({100.0 * a, 100.0 * b, 100.0 * c, tx, ty});
            s.x.push_back(tx);
            s.y.push_back(ty);
            s.z.push_back(a);
        }
        if (s.x.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "All mixtures sum to zero.");
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "TERNARYPLOT";
        note_dropped(out, mn->dropped_rows);
        if (zero_rows > 0) out.warnings.push_back(std::to_string(zero_rows) + " row(s) whose components sum to 0 ignored.");
        out.title = p.title;
        const std::size_t mixtures = tbl.rows.size();
        out.scalars["n"] = static_cast<double>(mixtures);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Ternary composition plot of " + std::to_string(mixtures) + " mixtures.";
        return out;
    }
};

// ============================================================================
// 10. TRELLIS — Trellis Plots (Conditioned Small Multiples)
// ============================================================================
class TrellisProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("TRELLIS", "Trellis Plots", "Plot/Multivariate/Trellis Plots", "Plot",
                         "Conditioned multi-panel scatterplots of Y vs X split by a conditioning factor.",
                         {"trellis", "facet", "multipanel"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Response variable", {}},
            {"X", "X Variable", InputKind::NumericColumn, true, "Predictor variable", {}},
            {"Group", "Conditioning Factor", InputKind::AnyColumn, true, "Panel grouping column", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Panel Summaries", OutputKind::Table, true, {}},
            {"plot", "Trellis Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto xname = pick_input(req, {"X"});
        const auto yname = pick_input(req, {"Y", "Data"});
        const auto gname = pick_input(req, {"Group", "Panel", "Factor"});
        const auto* xc = db.resolve_column(xname);
        const auto* yc = db.resolve_column(yname);
        const auto* gc = db.resolve_column(gname);
        if (!xc || !yc || !gc) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Missing X, Y, or Group column.");

        std::map<std::string, std::pair<std::vector<double>, std::vector<double>>> panels;
        std::vector<std::string> order;
        std::size_t missing = 0;
        const std::size_t n = std::min({xc->size(), yc->size(), gc->size()});
        for (std::size_t r = 0; r < n; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double xv = xc->as_double(r), yv = yc->as_double(r);
            if (!st::core::is_finite_data(xv) || !st::core::is_finite_data(yv) || gc->is_missing(r)) {
                ++missing;
                continue;
            }
            const std::string g = gc->as_string(r);
            if (panels.find(g) == panels.end()) order.push_back(g);
            panels[g].first.push_back(xv);
            panels[g].second.push_back(yv);
        }
        if (order.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid trellis observations.");

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Panel Statistics";
        tbl.headers = {"Panel", "n", "Mean(X)", "Mean(Y)", "Pearson r"};

        PlotSpec p;
        p.key = "plot";
        p.title = "Trellis Plot: " + yc->name + " vs " + xc->name + " | " + gc->name;
        p.kind = PlotKind::MultiPanel;
        p.x_label = xc->name;
        p.y_label = yc->name;
        for (std::size_t i = 0; i < order.size(); ++i) {
            const auto& [px, py] = panels.at(order[i]);
            const auto sx = st::math::compute_summary_stats(px);
            const auto sy = st::math::compute_summary_stats(py);
            const double r = pearson_or_nan(px, py);
            tbl.rows.push_back({order[i], static_cast<std::int64_t>(px.size()), sx.mean, sy.mean, r});
            PlotSeries s;
            s.name = order[i];
            s.kind = PlotKind::Scatter;
            s.x = px;
            s.y = py;
            s.color = palette_color(i);
            p.series.push_back(std::move(s));
        }

        ProcedureOutput out;
        out.procedure_id = "TRELLIS";
        note_dropped(out, missing);
        out.title = p.title;
        out.scalars["n_panels"] = static_cast<double>(order.size());
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Trellis multi-panel plot with " + std::to_string(order.size()) + " conditioning panels.";
        return out;
    }
};

// ============================================================================
// 11. USMAP — Demographic Map (US States)
// ============================================================================
class UsMapProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("USMAP", "Demographic Map", "Statlets/Mapping/Demographic Map", "Statlets",
                         "Maps numeric values onto US state geographic centroids with summary statistics.",
                         {"map", "us", "choropleth", "geo"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Region", "State / Region", InputKind::AnyColumn, true, "US state code or name", {}},
            {"Value", "Data Value", InputKind::NumericColumn, true, "Value to map", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Mapped Regions", OutputKind::Table, true, {}},
            {"plot", "US Demographic Map", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto rname = pick_input(req, {"Region", "State", "Location"});
        const auto vname = pick_input(req, {"Value", "Data", "Count"});
        const auto* rc = db.resolve_column(rname);
        const auto* vc = db.resolve_column(vname);
        if (!rc || !vc) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Missing Region or Value column.");

        const std::size_t n = std::min(rc->size(), vc->size());
        std::vector<double> vals;
        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Matched US State Values";
        tbl.headers = {"Region", "Code", "Lon", "Lat", "Value"};
        PlotSpec p;
        p.key = "plot";
        p.title = "US Demographic Map: " + vc->name;
        p.kind = PlotKind::GeoMap;
        p.x_label = "Longitude";
        p.y_label = "Latitude";
        PlotSeries s;
        s.name = vc->name;
        s.kind = PlotKind::GeoMap;
        s.color = palette_color(0);

        std::size_t matched = 0, missing = 0, unknown = 0;
        std::string unknown_names, duplicates;
        std::set<std::string> seen, unknown_seen, repeated;
        for (std::size_t r = 0; r < n; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double v = vc->as_double(r);
            if (rc->is_missing(r) || !st::core::is_finite_data(v)) {
                ++missing;
                continue;
            }
            const std::string key = rc->as_string(r);
            const auto* st_info = find_us_state(key);
            if (!st_info) {
                ++unknown;
                if (unknown_seen.insert(key).second && unknown_seen.size() <= 5) unknown_names += (unknown_names.empty() ? "" : ", ") + key;
                continue;
            }
            if (!seen.insert(st_info->abbr).second && repeated.insert(st_info->abbr).second) duplicates += (duplicates.empty() ? "" : ", ") + std::string(st_info->abbr);
            ++matched;
            vals.push_back(v);
            tbl.rows.push_back({std::string(st_info->name), std::string(st_info->abbr),
                                st_info->lon, st_info->lat, v});
            s.x.push_back(st_info->lon);
            s.y.push_back(st_info->lat);
            s.z.push_back(v);
            s.labels.push_back(st_info->abbr);
        }
        if (matched == 0) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No recognized US state names/codes found.");
        }
        const auto sv = st::math::compute_summary_stats(vals);
        const double span = sv.range > 0.0 ? sv.range : 1.0;
        for (double v : s.z) s.size.push_back(8.0 + 22.0 * (v - sv.minimum) / span);
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "USMAP";
        note_dropped(out, missing);
        if (unknown > 0) {
            out.warnings.push_back(std::to_string(unknown) + " row(s) not recognized as US states and not mapped: " + unknown_names +
                                   (unknown_seen.size() > 5 ? " and others." : "."));
        }
        if (!duplicates.empty()) out.warnings.push_back("States listed more than once are drawn on top of each other: " + duplicates + ".");
        out.title = p.title;
        out.scalars["matched_states"] = static_cast<double>(matched);
        out.scalars["mean"] = sv.mean;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "US demographic map matched " + std::to_string(matched) + " state(s) for " + vc->name + ".";
        return out;
    }
};

// ============================================================================
// 12. VENNEULER — Venn and Euler Diagrams
// ============================================================================
class VennEulerProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("VENNEULER", "Venn and Euler Diagrams", "Plot/Specialized/Venn and Euler Diagrams", "Plot",
                         "Draws sets as circles with area-proportional sizes and overlaps; reports every region and the fit residuals.",
                         {"venn", "euler", "sets", "overlap"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Sets", "Sets", InputKind::AnyColumnList, true,
             "Two or more indicator columns, or one column of set combinations such as A, B, A&B", {}},
            {"Sizes", "Sizes", InputKind::NumericColumn, false,
             "With one combination column: items in exactly that combination", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Set & Intersection Table", OutputKind::Table, true, {}},
            {"regions", "Regions and Fit Residuals", OutputKind::Table, true, {}},
            {"plot", "Venn / Euler Diagram", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto names = pick_input_list(req, {"Sets", "Data", "Columns"});
        if (names.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Specify the set columns.");
        std::vector<const st::model::Column*> cols;
        for (const auto& name : names) {
            const auto* c = db.resolve_column(name);
            if (!c) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + name);
            cols.push_back(c);
        }
        const auto sizes_r = resolve_optional(db, req, {"Sizes", "Size", "Counts"});
        if (!sizes_r) return sizes_r.error();
        if (*sizes_r && cols.size() != 1) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Use 'Sizes' with a single column of set combinations.");
        }

        ProcedureOutput out;
        std::vector<std::string> sets;
        std::map<std::uint32_t, double> regions;  // bit j set: inside set j; exclusive counts
        double n_items = 0.0;
        if (cols.size() == 1) {
            const auto* c = cols[0];
            const auto* w = *sizes_r;
            if (w && w->type == st::model::ColumnType::Text) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column is not numeric: " + w->name);
            }
            std::size_t missing = 0;
            for (std::size_t r = 0; r < c->size(); ++r) {
                if (req.is_row_excluded(r)) continue;
                const double v = !w ? 1.0 : (r < w->size() ? w->as_double(r) : kNaN);
                if (c->is_missing(r) || !st::core::is_finite_data(v)) {
                    ++missing;
                    continue;
                }
                if (v < 0.0) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                                "Set sizes must not be negative (row " + std::to_string(r + 1) + ").");
                }
                std::uint32_t mask = 0;
                std::istringstream in(c->as_string(r));
                for (std::string part; std::getline(in, part, '&');) {
                    const auto b = part.find_first_not_of(" \t");
                    if (b == std::string::npos) continue;
                    part = part.substr(b, part.find_last_not_of(" \t") - b + 1);
                    auto it = std::find(sets.begin(), sets.end(), part);
                    if (it == sets.end()) {
                        if (sets.size() == kMaxSets) return too_many_sets();
                        it = sets.insert(sets.end(), part);
                    }
                    mask |= std::uint32_t{1} << static_cast<unsigned>(it - sets.begin());
                }
                if (mask == 0) {
                    ++missing;
                    continue;
                }
                regions[mask] += v;
                n_items += v;
            }
            note_dropped(out, missing);
        } else {
            if (cols.size() > kMaxSets) return too_many_sets();
            std::size_t n = cols[0]->size();
            for (const auto* c : cols) {
                sets.push_back(c->name);
                n = std::min(n, c->size());
            }
            for (std::size_t r = 0; r < n; ++r) {
                if (req.is_row_excluded(r)) continue;
                std::uint32_t mask = 0;
                for (std::size_t j = 0; j < cols.size(); ++j) {
                    if (is_member(cols[j], r)) mask |= std::uint32_t{1} << j;
                }
                n_items += 1.0;
                if (mask != 0) regions[mask] += 1.0;
            }
        }
        const std::size_t k = sets.size();
        if (k < 2) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Need at least 2 sets.");

        std::vector<double> size(k, 0.0);
        std::vector<std::vector<double>> inter(k, std::vector<double>(k, 0.0));
        double covered = 0.0;
        for (const auto& [mask, cnt] : regions) {
            covered += cnt;
            for (std::size_t i = 0; i < k; ++i) {
                if (!(mask >> i & 1u)) continue;
                size[i] += cnt;
                for (std::size_t j = 0; j < k; ++j) {
                    if (mask >> j & 1u) inter[i][j] += cnt;
                }
            }
        }
        if (covered <= 0.0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "All sets are empty.");

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Set Sizes and Pairwise Overlaps";
        tbl.headers = {"Set / Intersection", "Count", "Jaccard Index"};
        for (std::size_t j = 0; j < k; ++j) tbl.rows.push_back({sets[j], size[j], size[j] > 0.0 ? 1.0 : kNaN});
        double first_jaccard = kNaN;
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t j = i + 1; j < k; ++j) {
                const double uni = size[i] + size[j] - inter[i][j];
                const double jac = uni > 0.0 ? inter[i][j] / uni : kNaN;
                if (i == 0 && j == 1) first_jaccard = jac;
                tbl.rows.push_back({sets[i] + " ∩ " + sets[j], inter[i][j], jac});
            }
        }

        const auto circles = place_circles(size, inter);
        const auto fitted = region_areas(circles);
        TableOutput reg;
        reg.key = "regions";
        reg.title = "Diagram Regions";
        reg.headers = {"Region", "Count", "Drawn Area", "Residual"};
        reg.footnotes = {"Count = items in exactly these sets and no others. Drawn area is in the same units as the counts."};
        double worst = 0.0;
        auto masks = regions;
        for (const auto& [mask, area] : fitted) {
            (void)area;
            masks.try_emplace(mask, 0.0);
        }
        for (const auto& [mask, cnt] : masks) {
            std::string label;
            for (std::size_t j = 0; j < k; ++j) {
                if (mask >> j & 1u) label += (label.empty() ? "" : "&") + sets[j];
            }
            const auto it = fitted.find(mask);
            const double area = it == fitted.end() ? 0.0 : it->second;
            // Areas come from a fine grid; slivers below its resolution are not regions.
            if (cnt == 0.0 && area < 0.002 * covered) continue;
            worst = std::max(worst, std::abs(cnt - area));
            reg.rows.push_back({label, cnt, area, cnt - area});
        }

        PlotSpec p;
        p.key = "plot";
        p.title = "Venn / Euler Diagram";
        p.kind = PlotKind::Diagram;
        PlotSeries text;
        text.name = "Labels";
        text.kind = PlotKind::Scatter;
        text.show_markers = false;
        for (std::size_t j = 0; j < k; ++j) {
            PlotSeries s;
            s.name = sets[j];
            s.kind = PlotKind::Line;
            s.show_line = true;
            s.show_markers = false;
            s.color = palette_color(j);
            for (int a = 0; a <= 72; ++a) {
                const double t = 2.0 * kPi * a / 72.0;
                s.x.push_back(circles[j].x + circles[j].r * std::cos(t));
                s.y.push_back(circles[j].y + circles[j].r * std::sin(t));
            }
            p.series.push_back(std::move(s));
            text.x.push_back(circles[j].x);
            text.y.push_back(circles[j].y);
            text.labels.push_back(sets[j] + " (" + fmt_num(size[j]) + ")");
        }
        p.series.push_back(std::move(text));

        out.procedure_id = "VENNEULER";
        out.title = p.title;
        if (worst > 0.02 * covered) {
            out.warnings.push_back("Circles cannot show these overlaps exactly; see the residuals (largest: " + fmt_num(worst, 4) + ").");
        }
        out.scalars["n_sets"] = static_cast<double>(k);
        out.scalars["jaccard_12"] = first_jaccard;
        out.scalars["max_residual"] = worst;
        out.tables.push_back(std::move(tbl));
        out.tables.push_back(std::move(reg));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Venn/Euler diagram across " + std::to_string(k) + " sets (n = " + fmt_num(n_items) + ").";
        return out;
    }

private:
    static constexpr std::size_t kMaxSets = 10;
    struct Circle {
        double x{0.0}, y{0.0}, r{0.0};
    };

    static st::core::Error too_many_sets() {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "At most 10 sets can be drawn.");
    }

    static bool is_member(const st::model::Column* c, std::size_t r) {
        if (c->is_missing(r)) return false;
        if (c->type == st::model::ColumnType::Numeric) return c->as_double(r) > 0.0;
        const auto s = to_lower_ascii(c->as_string(r));
        return !(s.empty() || s == "0" || s == "false" || s == "no" || s == "n");
    }

    static double lens_area(double a, double b, double d) {
        if (d >= a + b) return 0.0;
        if (d <= std::abs(a - b)) return kPi * std::min(a, b) * std::min(a, b);
        const double ca = std::clamp((d * d + a * a - b * b) / (2.0 * d * a), -1.0, 1.0);
        const double cb = std::clamp((d * d + b * b - a * a) / (2.0 * d * b), -1.0, 1.0);
        const double ta = std::acos(ca), tb = std::acos(cb);
        return a * a * (ta - ca * std::sin(ta)) + b * b * (tb - cb * std::sin(tb));
    }

    // Radii give each circle an area equal to its set size. Centre distances are chosen so that each pair
    // overlaps by its intersection; with 3+ sets the distances are matched by least squares.
    static std::vector<Circle> place_circles(const std::vector<double>& size, const std::vector<std::vector<double>>& inter) {
        const std::size_t k = size.size();
        std::vector<Circle> c(k);
        double rmax = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            c[i].r = std::sqrt(size[i] / kPi);
            rmax = std::max(rmax, c[i].r);
        }
        std::vector<std::vector<double>> want(k, std::vector<double>(k, 0.0));
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t j = i + 1; j < k; ++j) {
                double lo = std::abs(c[i].r - c[j].r), hi = c[i].r + c[j].r;
                if (inter[i][j] <= 0.0) lo = hi;
                for (int it = 0; it < 60 && lo < hi; ++it) {
                    const double mid = 0.5 * (lo + hi);
                    (lens_area(c[i].r, c[j].r, mid) > inter[i][j] ? lo : hi) = mid;
                }
                want[i][j] = 0.5 * (lo + hi);
            }
        }
        if (k == 2) {
            c[1].x = want[0][1];
            return c;
        }
        for (std::size_t i = 0; i < k; ++i) {
            const double t = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(k);
            c[i].x = rmax * std::cos(t);
            c[i].y = rmax * std::sin(t);
        }
        for (int it = 0; it < 4000; ++it) {
            for (std::size_t i = 0; i < k; ++i) {
                for (std::size_t j = i + 1; j < k; ++j) {
                    double dx = c[j].x - c[i].x, dy = c[j].y - c[i].y;
                    double d = std::hypot(dx, dy);
                    if (d < 1e-9 * rmax) {
                        dx = d = 1e-9 * rmax;
                        dy = 0.0;
                    }
                    if (inter[i][j] <= 0.0 && d >= want[i][j]) continue;  // disjoint sets may sit further apart
                    const double step = 0.5 / static_cast<double>(k - 1) * (d - want[i][j]) / d;
                    c[i].x += step * dx;
                    c[i].y += step * dy;
                    c[j].x -= step * dx;
                    c[j].y -= step * dy;
                }
            }
        }
        return c;
    }

    static std::map<std::uint32_t, double> region_areas(const std::vector<Circle>& c) {
        double x0 = c[0].x - c[0].r, x1 = c[0].x + c[0].r, y0 = c[0].y - c[0].r, y1 = c[0].y + c[0].r;
        for (const auto& q : c) {
            x0 = std::min(x0, q.x - q.r);
            x1 = std::max(x1, q.x + q.r);
            y0 = std::min(y0, q.y - q.r);
            y1 = std::max(y1, q.y + q.r);
        }
        constexpr int kGrid = 600;
        const double hx = (x1 - x0) / kGrid, hy = (y1 - y0) / kGrid;
        std::map<std::uint32_t, double> areas;
        for (int i = 0; i < kGrid; ++i) {
            const double x = x0 + (i + 0.5) * hx;
            for (int j = 0; j < kGrid; ++j) {
                const double y = y0 + (j + 0.5) * hy;
                std::uint32_t mask = 0;
                for (std::size_t s = 0; s < c.size(); ++s) {
                    const double dx = x - c[s].x, dy = y - c[s].y;
                    if (dx * dx + dy * dy < c[s].r * c[s].r) mask |= std::uint32_t{1} << s;
                }
                if (mask != 0) areas[mask] += hx * hy;
            }
        }
        return areas;
    }
};

}  // namespace

void register_plots_multiv_procedures(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<ChernoffProc>());
    registry.register_procedure(std::make_shared<FactorMeansProc>());
    registry.register_procedure(std::make_shared<MultiVariProc>());
    registry.register_procedure(std::make_shared<ParallelCoordsProc>());
    registry.register_procedure(std::make_shared<PolarPlotProc>());
    registry.register_procedure(std::make_shared<RadarPlotProc>());
    registry.register_procedure(std::make_shared<SphericalPlotProc>());
    registry.register_procedure(std::make_shared<StarGlyphsProc>());
    registry.register_procedure(std::make_shared<TernaryPlotProc>());
    registry.register_procedure(std::make_shared<TrellisProc>());
    registry.register_procedure(std::make_shared<UsMapProc>());
    registry.register_procedure(std::make_shared<VennEulerProc>());
}

}  // namespace st::proc
