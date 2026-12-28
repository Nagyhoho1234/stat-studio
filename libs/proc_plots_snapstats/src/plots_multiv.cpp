#include "plots_helpers.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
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
        const double span = s.range > 1e-12 ? s.range : 1.0;
        out[j].reserve(cols[j].size());
        for (double v : cols[j]) out[j].push_back(std::clamp((v - s.minimum) / span, 0.0, 1.0));
    }
    return out;
}

// ============================================================================
// 1. CHERNOFF — Chernoff Faces
// ============================================================================
class ChernoffProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("CHERNOFF", "Chernoff Faces", "Plot/Multivariate/Chernoff Faces", "Plot",
                         "Maps multivariate observations onto normalized Chernoff facial feature parameters.",
                         {"chernoff", "glyph", "multivariate"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Variables", InputKind::NumericColumnList, true, "Multivariate columns", {}},
            {"Labels", "Case Labels", InputKind::AnyColumn, false, "Optional observation labels", {}}
        };
    }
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
        const auto lname = pick_input(req, {"Labels"});
        const st::model::Column* lc = lname.empty() ? nullptr : db.resolve_column(lname);

        TableOutput tbl;
        tbl.key = "features";
        tbl.title = "Normalized Chernoff Feature Assignments ([0, 1])";
        tbl.headers.push_back("Case");
        for (std::size_t j = 0; j < k; ++j) {
            tbl.headers.push_back(mn->names[j] + " [" + kFeatures[j % 10] + "]");
        }
        const std::size_t show_n = std::min<std::size_t>(n, 100);
        for (std::size_t i = 0; i < show_n; ++i) {
            std::vector<CellValue> row;
            row.push_back(lc ? lc->as_string(mn->row_indices[i]) : ("Case " + std::to_string(i + 1)));
            for (std::size_t j = 0; j < k; ++j) row.push_back(norm[j][i]);
            tbl.rows.push_back(std::move(row));
        }

        PlotSpec p;
        p.key = "plot";
        p.title = "Chernoff Faces (Normalized Feature Profile)";
        p.kind = PlotKind::Diagram;
        p.x_label = "Feature";
        p.y_label = "Normalized Value [0, 1]";
        for (std::size_t i = 0; i < std::min<std::size_t>(n, 12); ++i) {
            PlotSeries s;
            s.name = lc ? lc->as_string(mn->row_indices[i]) : ("Case " + std::to_string(i + 1));
            s.kind = PlotKind::Radar;
            s.show_line = true;
            s.color = palette_color(i);
            for (std::size_t j = 0; j < k; ++j) {
                s.x.push_back(static_cast<double>(j));
                s.y.push_back(norm[j][i]);
                s.labels.push_back(kFeatures[j % 10]);
            }
            p.series.push_back(std::move(s));
        }

        ProcedureOutput out;
        out.procedure_id = "CHERNOFF";
        out.title = "Chernoff Faces";
        out.scalars["n_cases"] = static_cast<double>(n);
        out.scalars["n_vars"] = static_cast<double>(k);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Chernoff faces mapped " + std::to_string(k) + " variable(s) across " + std::to_string(n) + " case(s).";
        return out;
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

        double xpos = 1.0;
        for (std::size_t fi = 0; fi < factors.size(); ++fi) {
            auto gd = get_grouped_numeric(db, req, resp_name, factors[fi]);
            if (!gd) return gd.error();
            PlotSeries s;
            s.name = gd->group_name;
            s.kind = PlotKind::ErrorBar;
            s.show_line = true;
            s.color = palette_color(fi);
            for (const auto& lv : gd->order) {
                const auto st_lv = st::math::compute_summary_stats(gd->groups.at(lv));
                tbl.rows.push_back({gd->group_name, lv, static_cast<std::int64_t>(st_lv.count),
                                    st_lv.mean, st_lv.stddev, st_lv.std_error});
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
                         "Decomposes process variation into within-group, between-group, and time/factor components.",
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
                                s.minimum, s.mean, s.maximum, s.range, s.stddev});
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

        const auto gname = pick_input(req, {"Group", "Color"});
        const st::model::Column* gc = gname.empty() ? nullptr : db.resolve_column(gname);
        std::map<std::string, std::size_t> gcolor;
        const std::size_t limit = std::min<std::size_t>(n, 150);
        for (std::size_t i = 0; i < limit; ++i) {
            PlotSeries s;
            std::string grp = gc ? gc->as_string(mn->row_indices[i]) : ("Obs " + std::to_string(i + 1));
            if (gcolor.find(grp) == gcolor.end()) gcolor[grp] = gcolor.size();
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

        const auto lname = pick_input(req, {"Labels"});
        const st::model::Column* lc = lname.empty() ? nullptr : db.resolve_column(lname);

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
        for (std::size_t i = 0; i < std::min<std::size_t>(n, 10); ++i) {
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
            if (i < 100) tbl.rows.push_back({r, mn->cols[1][i], mn->cols[2][i], x, y, z});
            s.x.push_back(x);
            s.y.push_back(y);
            s.z.push_back(z);
            s.size.push_back(7.0);
        }
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "SPHERICALPLOT";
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
        const auto lname = pick_input(req, {"Labels"});
        const st::model::Column* lc = lname.empty() ? nullptr : db.resolve_column(lname);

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
        for (std::size_t i = 0; i < std::min<std::size_t>(n, 16); ++i) {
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
        const double h = std::sqrt(3.0) * 0.5;
        for (std::size_t i = 0; i < n; ++i) {
            const double sum = mn->cols[0][i] + mn->cols[1][i] + mn->cols[2][i];
            if (sum <= 1e-12) continue;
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
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "TERNARYPLOT";
        out.title = p.title;
        out.scalars["n"] = static_cast<double>(tbl.rows.size());
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Ternary composition plot of " + std::to_string(tbl.rows.size()) + " mixtures.";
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
        const std::size_t n = std::min({xc->size(), yc->size(), gc->size()});
        for (std::size_t r = 0; r < n; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double xv = xc->as_double(r), yv = yc->as_double(r);
            if (!st::core::is_finite_data(xv) || !st::core::is_finite_data(yv) || gc->is_missing(r)) continue;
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
            const double r = px.size() >= 2 ? st::math::correlation_pearson(px, py) : 0.0;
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

        std::size_t matched = 0;
        for (std::size_t r = 0; r < n; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double v = vc->as_double(r);
            if (rc->is_missing(r) || !st::core::is_finite_data(v)) continue;
            const std::string key = rc->as_string(r);
            const auto* st_info = find_us_state(key);
            if (!st_info) continue;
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
        const double span = sv.range > 1e-12 ? sv.range : 1.0;
        for (double v : s.z) s.size.push_back(8.0 + 22.0 * (v - sv.minimum) / span);
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "USMAP";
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
                         "Computes set sizes, pairwise intersections, and Jaccard indices for categorical/binary sets.",
                         {"venn", "euler", "sets", "overlap"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Sets", "Set Indicator Columns", InputKind::AnyColumnList, true, "Two or more binary/indicator columns", {}}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Set & Intersection Table", OutputKind::Table, true, {}},
            {"plot", "Venn / Euler Diagram", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto names = pick_input_list(req, {"Sets", "Data", "Columns"});
        if (names.size() < 2) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Need at least 2 set columns.");

        std::vector<const st::model::Column*> cols;
        std::size_t n = 0;
        for (const auto& name : names) {
            const auto* c = db.resolve_column(name);
            if (!c) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + name);
            cols.push_back(c);
            n = n == 0 ? c->size() : std::min(n, c->size());
        }

        auto is_member = [](const st::model::Column* c, std::size_t r) {
            if (c->is_missing(r)) return false;
            if (c->type == st::model::ColumnType::Numeric) return c->as_double(r) > 0.0;
            const auto s = to_lower_ascii(c->as_string(r));
            return !(s.empty() || s == "0" || s == "false" || s == "no" || s == "n");
        };

        const std::size_t k = cols.size();
        std::vector<std::int64_t> sizes(k, 0);
        for (std::size_t r = 0; r < n; ++r) {
            if (req.is_row_excluded(r)) continue;
            for (std::size_t j = 0; j < k; ++j) {
                if (is_member(cols[j], r)) ++sizes[j];
            }
        }

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Set Sizes and Pairwise Overlaps";
        tbl.headers = {"Set / Intersection", "Count", "Jaccard Index"};
        for (std::size_t j = 0; j < k; ++j) {
            tbl.rows.push_back({cols[j]->name, sizes[j], 1.0});
        }
        double first_jaccard = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            for (std::size_t j = i + 1; j < k; ++j) {
                std::int64_t inter = 0, uni = 0;
                for (std::size_t r = 0; r < n; ++r) {
                    if (req.is_row_excluded(r)) continue;
                    const bool a = is_member(cols[i], r);
                    const bool b = is_member(cols[j], r);
                    if (a && b) ++inter;
                    if (a || b) ++uni;
                }
                const double jac = uni > 0 ? static_cast<double>(inter) / static_cast<double>(uni) : 0.0;
                if (i == 0 && j == 1) first_jaccard = jac;
                tbl.rows.push_back({cols[i]->name + " ∩ " + cols[j]->name, inter, jac});
            }
        }

        PlotSpec p;
        p.key = "plot";
        p.title = "Venn / Euler Diagram";
        p.kind = PlotKind::Diagram;
        PlotSeries s;
        s.name = "Sets";
        s.kind = PlotKind::Bubble;
        for (std::size_t j = 0; j < k; ++j) {
            const double ang = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(k);
            s.x.push_back(std::cos(ang));
            s.y.push_back(std::sin(ang));
            s.z.push_back(static_cast<double>(sizes[j]));
            s.size.push_back(20.0 + 40.0 * std::sqrt(static_cast<double>(sizes[j]) / std::max(1.0, static_cast<double>(n))));
            s.labels.push_back(cols[j]->name + " (" + std::to_string(sizes[j]) + ")");
        }
        p.series.push_back(std::move(s));

        ProcedureOutput out;
        out.procedure_id = "VENNEULER";
        out.title = p.title;
        out.scalars["n_sets"] = static_cast<double>(k);
        out.scalars["jaccard_12"] = first_jaccard;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Venn/Euler diagram across " + std::to_string(k) + " sets (n = " + std::to_string(n) + " rows).";
        return out;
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
