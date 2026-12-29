#include "plots_helpers.hpp"

#include "st/engine/registry.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/math/goodness_of_fit.hpp"
#include "st/math/linalg.hpp"
#include "st/math/nonparametric.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace st::proc {
namespace {

using namespace st::engine;
using namespace st::proc::ps;

// Helper to compute exact mean CI half-width using Student-t.
double mean_ci_hw(const st::math::SummaryStats& s, double conf) {
    if (s.count < 2) return kNaN;  // no interval from a single value
    const double alpha = 1.0 - conf;
    return st::math::t_quantile(1.0 - alpha * 0.5, static_cast<double>(s.count - 1)) * s.std_error;
}

// Category weights: non-negative numbers; a missing weight drops the row, a negative one is an error.
struct Weighted {
    std::vector<std::string> order;
    std::map<std::string, double> totals;
    double grand{0.0};
    std::size_t dropped{0};
};
st::core::Result<Weighted> weigh_categories(const CatCol& cat, const st::model::Column* wc) {
    if (wc && wc->type == st::model::ColumnType::Text) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column is not numeric: " + wc->name);
    }
    Weighted w;
    w.dropped = cat.missing_count;
    for (std::size_t i = 0; i < cat.values.size(); ++i) {
        double v = 1.0;
        if (wc) {
            v = wc->as_double(cat.row_indices[i]);
            if (!st::core::is_finite_data(v)) {
                ++w.dropped;
                continue;
            }
            if (v < 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Negative value in '" + wc->name + "' (row " +
                                                std::to_string(cat.row_indices[i] + 1) + "); counts must be 0 or more.");
            }
        }
        if (w.totals.find(cat.values[i]) == w.totals.end()) w.order.push_back(cat.values[i]);
        w.totals[cat.values[i]] += v;
        w.grand += v;
    }
    if (w.grand <= 0.0) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData, "The counts must add up to more than 0.");
    }
    return w;
}

// Data columns plus an optional X column, all complete rows only. Without X, x = 1..n.
struct SeriesWithX {
    MultiNum mn;               // the data columns only
    std::vector<double> x;
    std::string x_name{"Index"};
};
st::core::Result<SeriesWithX> get_series_with_x(const st::model::DataBook& db, const ProcedureRequest& req,
                                                std::vector<std::string> data, const std::string& x_name) {
    if (data.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "No numeric columns specified.");
    if (!x_name.empty()) data.push_back(x_name);
    auto mn = get_multi_numeric(db, req, data);
    if (!mn) return mn.error();
    if (mn->row_indices.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No complete rows.");
    SeriesWithX s;
    s.mn = std::move(*mn);
    if (!x_name.empty()) {
        s.x = std::move(s.mn.cols.back());
        s.x_name = s.mn.names.back();
        s.mn.cols.pop_back();
        s.mn.names.pop_back();
    } else {
        for (std::size_t i = 0; i < s.mn.row_indices.size(); ++i) s.x.push_back(static_cast<double>(i + 1));
    }
    return s;
}

// ============================================================================
// 1. XYPLOT — X-Y Plot
// ============================================================================
class XyPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("XYPLOT", "X-Y Plot", "Plot/Scatterplots/X-Y Plot", "Plot",
                         "Two-dimensional scatterplot of Y versus X with optional trend line and correlation summary.",
                         {"scatter", "xy", "plot"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Dependent variable", {}},
            {"X", "X Variable", InputKind::NumericColumn, true, "Independent variable", {}},
            {"Labels", "Point Labels", InputKind::AnyColumn, false, "Optional point label column", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"fit_line", "Show Trend Line", OptionKind::Bool, true, 0, 0, false, {}, "Overlay OLS regression line"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary", OutputKind::Table, true, {}},
            {"plot", "X-Y Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto y_name = pick_input(req, {"Y", "Data", "Response"});
        const auto x_name = pick_input(req, {"X", "Predictor"});
        auto mn = get_multi_numeric(db, req, {x_name, y_name});
        if (!mn) return mn.error();
        const auto& xs = mn->cols[0];
        const auto& ys = mn->cols[1];
        const std::size_t n = xs.size();
        if (n < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 2 (X,Y) pairs.");

        const double r = pearson_or_nan(xs, ys);
        const double rho = spearman_or_nan(xs, ys);
        const auto sx = st::math::compute_summary_stats(xs);
        const auto sy = st::math::compute_summary_stats(ys);

        Eigen::MatrixXd X(static_cast<Eigen::Index>(n), 2);
        Eigen::VectorXd vy(static_cast<Eigen::Index>(n));
        for (std::size_t i = 0; i < n; ++i) {
            X(static_cast<Eigen::Index>(i), 0) = 1.0;
            X(static_cast<Eigen::Index>(i), 1) = xs[i];
            vy(static_cast<Eigen::Index>(i)) = ys[i];
        }
        const bool x_varies = !is_constant(xs);
        auto ols = st::math::fit_ols(X, vy, true);

        ProcedureOutput out;
        out.procedure_id = "XYPLOT";
        out.title = "X-Y Plot: " + mn->names[1] + " vs " + mn->names[0];
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["r"] = r;
        out.scalars["r_squared"] = r * r;
        out.scalars["spearman_rho"] = rho;
        if (x_varies && ols) {
            out.scalars["intercept"] = ols->beta(0);
            out.scalars["slope"] = ols->beta(1);
        }

        if (!x_varies) out.warnings.push_back("X is constant: the correlation and the trend line are not computable.");
        else if (is_constant(ys)) out.warnings.push_back("Y is constant: the correlation is not computable.");

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "X-Y Plot Summary";
        tbl.headers = {"Statistic", "Value"};
        tbl.rows.push_back({"Pairs (n)", static_cast<std::int64_t>(n)});
        tbl.rows.push_back({"Mean(" + mn->names[0] + ")", sx.mean});
        tbl.rows.push_back({"Mean(" + mn->names[1] + ")", sy.mean});
        tbl.rows.push_back({"Pearson r", r});
        tbl.rows.push_back({"R-Squared", r * r});
        tbl.rows.push_back({"Spearman rho", rho});
        if (x_varies && ols) {
            tbl.rows.push_back({"Intercept", ols->beta(0)});
            tbl.rows.push_back({"Slope", ols->beta(1)});
            tbl.rows.push_back({"OLS p-value", n > 2 ? st::math::f_sf(ols->f_stat, 1.0, static_cast<double>(n) - 2.0) : kNaN});
        }
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = mn->names[1] + " vs " + mn->names[0];
        p.kind = PlotKind::Scatter;
        p.x_label = mn->names[0];
        p.y_label = mn->names[1];

        PlotSeries pts;
        pts.name = mn->names[1];
        pts.kind = PlotKind::Scatter;
        pts.x = xs;
        pts.y = ys;
        pts.row_indices = mn->row_indices;
        pts.color = palette_color(0);
        const auto lc = resolve_optional(db, req, {"Labels", "Label"});
        if (!lc) return lc.error();
        if (*lc) for (std::size_t ri : mn->row_indices) pts.labels.push_back((*lc)->as_string(ri));
        p.series.push_back(std::move(pts));

        if (req.option_bool("fit_line", true) && x_varies && ols) {
            PlotSeries line;
            line.name = "OLS Fit";
            line.kind = PlotKind::Line;
            line.show_markers = false;
            line.show_line = true;
            line.color = "#DC2626";
            line.x = {sx.minimum, sx.maximum};
            line.y = {ols->beta(0) + ols->beta(1) * sx.minimum,
                      ols->beta(0) + ols->beta(1) * sx.maximum};
            p.series.push_back(std::move(line));
            p.subtitle = "r = " + fmt_num(r, 4) + ", Y = " + fmt_num(ols->beta(0), 4) + " + " + fmt_num(ols->beta(1), 4) + "X";
        }
        out.plots.push_back(std::move(p));
        out.analysis_summary = "X-Y scatterplot of " + mn->names[1] + " vs " + mn->names[0] +
                               " (n = " + std::to_string(n) + ", Pearson r = " + fmt_num(r, 4) + ").";
        return out;
    }
};

// ============================================================================
// 2. MXYPLOT — Multiple X-Y Plot
// ============================================================================
class MxyPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MXYPLOT", "Multiple X-Y Plot", "Plot/Scatterplots/Multiple X-Y Plot", "Plot",
                         "Overlay multiple Y series against a common X variable.",
                         {"scatter", "multi", "xy"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, true, "Common X variable", {}},
            {"Y", "Y Variables", InputKind::NumericColumnList, true, "One or more Y variables", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"connect_points", "Connect Points", OptionKind::Bool, false, 0, 0, false, {}, "Join the points of each series with a line"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Correlation Summary", OutputKind::Table, true, {}},
            {"plot", "Multiple X-Y Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto x_name = pick_input(req, {"X", "Time"});
        const auto y_names = pick_input_list(req, {"Y", "Data", "Columns"});
        if (y_names.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Specify at least one Y column.");
        std::vector<std::string> all_cols = {x_name};
        all_cols.insert(all_cols.end(), y_names.begin(), y_names.end());
        auto mn = get_multi_numeric(db, req, all_cols);
        if (!mn) return mn.error();
        const auto& xs = mn->cols[0];
        if (xs.size() < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 2 complete rows.");

        ProcedureOutput out;
        out.procedure_id = "MXYPLOT";
        out.title = "Multiple X-Y Plot";
        out.scalars["n"] = static_cast<double>(xs.size());
        out.scalars["n_series"] = static_cast<double>(y_names.size());

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Series Summary vs " + mn->names[0];
        tbl.headers = {"Series", "Mean", "Std. Dev.", "Pearson r vs X"};

        PlotSpec p;
        p.key = "plot";
        p.title = "Multiple X-Y Plot";
        p.kind = PlotKind::Scatter;
        p.x_label = mn->names[0];
        p.y_label = "Value";

        for (std::size_t j = 1; j < mn->cols.size(); ++j) {
            const auto& ys = mn->cols[j];
            const auto sy = st::math::compute_summary_stats(ys);
            const double r = pearson_or_nan(xs, ys);
            tbl.rows.push_back({mn->names[j], sy.mean, sy.stddev, r});

            PlotSeries s;
            s.name = mn->names[j];
            s.kind = PlotKind::Scatter;
            s.x = xs;
            s.y = ys;
            s.show_markers = true;
            s.show_line = req.option_bool("connect_points", false);
            s.color = palette_color(j - 1);
            p.series.push_back(std::move(s));
        }
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Multiple X-Y plot of " + std::to_string(y_names.size()) +
                               " series against " + mn->names[0] + " (n = " + std::to_string(xs.size()) + ").";
        return out;
    }
};

// ============================================================================
// 3. MXYZPLOT — Multiple X-Y-Z Plot
// ============================================================================
class MxyzPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MXYZPLOT", "Multiple X-Y-Z Plot", "Plot/Scatterplots/Multiple X-Y-Z Plot", "Plot",
                         "Three-dimensional scatterplot of one or more Z series over (X, Y) coordinates.",
                         {"3d", "xyz", "scatter"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, true, "X coordinate", {}},
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Y coordinate", {}},
            {"Z", "Z Variables", InputKind::NumericColumnList, true, "One or more Z variables", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "3D Summary", OutputKind::Table, true, {}},
            {"plot", "Multiple X-Y-Z Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto x_name = pick_input(req, {"X"});
        const auto y_name = pick_input(req, {"Y"});
        const auto z_names = pick_input_list(req, {"Z", "Data", "Columns"});
        if (z_names.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Specify at least one Z column.");
        std::vector<std::string> all_cols = {x_name, y_name};
        all_cols.insert(all_cols.end(), z_names.begin(), z_names.end());
        auto mn = get_multi_numeric(db, req, all_cols);
        if (!mn) return mn.error();
        if (mn->row_indices.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No complete (X,Y,Z) rows.");

        ProcedureOutput out;
        out.procedure_id = "MXYZPLOT";
        out.title = "Multiple X-Y-Z Plot";
        out.scalars["n"] = static_cast<double>(mn->row_indices.size());
        out.scalars["n_series"] = static_cast<double>(z_names.size());

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "X-Y-Z Variable Summary";
        tbl.headers = {"Variable", "Min", "Mean", "Max", "Std. Dev."};
        for (std::size_t j = 0; j < mn->cols.size(); ++j) {
            const auto s = st::math::compute_summary_stats(mn->cols[j]);
            tbl.rows.push_back({mn->names[j], s.minimum, s.mean, s.maximum, s.stddev});
        }
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = "Multiple X-Y-Z Plot";
        p.kind = PlotKind::Bubble;
        p.x_label = mn->names[0];
        p.y_label = mn->names[1];
        p.z_label = z_names.size() == 1 ? mn->names[2] : "Z";
        for (std::size_t j = 2; j < mn->cols.size(); ++j) {
            const auto sz = st::math::compute_summary_stats(mn->cols[j]);
            PlotSeries s;
            s.name = mn->names[j];
            s.kind = PlotKind::Bubble;
            s.x = mn->cols[0];
            s.y = mn->cols[1];
            s.z = mn->cols[j];
            s.size.reserve(s.z.size());
            const double span = sz.range > 0.0 ? sz.range : 1.0;
            for (double v : s.z) {
                s.size.push_back(6.0 + 18.0 * (v - sz.minimum) / span);
            }
            s.color = palette_color(j - 2);
            p.series.push_back(std::move(s));
        }
        out.plots.push_back(std::move(p));
        out.analysis_summary = "3D X-Y-Z plot for " + std::to_string(z_names.size()) +
                               " Z variable(s), n = " + std::to_string(mn->row_indices.size()) + ".";
        return out;
    }
};

// ============================================================================
// 4. XPLOT — 1D X Plot (jittered dot strip)
// ============================================================================
class XPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("XPLOT", "X Plot", "Plot/Exploratory Plots/X Plot", "Plot",
                         "One-dimensional strip plot with optional jittering and summary statistics.",
                         {"1d", "strip", "jitter"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric variable to plot", {}}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary Statistics", OutputKind::Table, true, {}},
            {"plot", "X Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        if (col->values.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No numeric data.");
        const auto s = st::math::compute_summary_stats(col->values);

        ProcedureOutput out;
        out.procedure_id = "XPLOT";
        out.title = "X Plot: " + col->name;
        out.scalars["n"] = static_cast<double>(s.count);
        out.scalars["mean"] = s.mean;
        out.scalars["median"] = s.median;
        out.scalars["stddev"] = s.stddev;

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Summary Statistics";
        tbl.headers = {"Statistic", "Value"};
        tbl.rows = {
            {"Count", static_cast<std::int64_t>(s.count)},
            {"Mean", s.mean}, {"Median", s.median}, {"Std. Dev.", s.stddev},
            {"Min", s.minimum}, {"Q1", s.q1}, {"Q3", s.q3}, {"Max", s.maximum}
        };
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = "X Plot: " + col->name;
        p.kind = PlotKind::Scatter;
        p.x_label = col->name;
        p.y_label = "Jitter";
        p.jitter_y = 0.25;
        PlotSeries ser;
        ser.name = col->name;
        ser.x = col->values;
        ser.y.resize(col->values.size(), 0.0);
        // Deterministic spread for visual separation even without client jitter.
        for (std::size_t i = 0; i < col->values.size(); ++i) {
            ser.y[i] = 0.2 * std::sin(static_cast<double>(i) * 2.399963);
        }
        ser.color = palette_color(0);
        p.series.push_back(std::move(ser));
        p.ref_lines.push_back({false, s.mean, "Mean", "#DC2626", "solid"});
        p.ref_lines.push_back({false, s.median, "Median", "#16A34A", "dash"});
        out.plots.push_back(std::move(p));
        out.analysis_summary = "One-dimensional X plot of " + col->name + " (n = " + std::to_string(s.count) + ").";
        return out;
    }
};

// ============================================================================
// 5. HISTOGRAM — Frequency Histogram
// ============================================================================
class HistogramProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("HISTOGRAM", "Frequency Histogram", "Plot/Exploratory Plots/Frequency Histogram", "Plot",
                         "Frequency histogram with optional kernel density estimate and normal overlay.",
                         {"histogram", "frequency", "density"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric variable", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"bins", "Number of Bins", OptionKind::Int, 0, 0, 200, true, {}, "0 = automatic (Sturges)"},
            {"show_kde", "Overlay KDE", OptionKind::Bool, true, 0, 0, false, {}, "Overlay Gaussian KDE"},
            {"show_normal", "Overlay Normal", OptionKind::Bool, true, 0, 0, false, {}, "Overlay fitted Normal curve"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Frequency Table", OutputKind::Table, true, {}},
            {"plot", "Histogram", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        if (col->values.size() < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 2 observations.");
        const auto bins = bounded_int(req, "bins", 0, 0, 200);
        if (!bins) return bins.error();
        const auto s = st::math::compute_summary_stats(col->values);
        const auto h = st::math::compute_histogram(col->values, *bins);

        ProcedureOutput out;
        out.procedure_id = "HISTOGRAM";
        out.title = "Frequency Histogram: " + col->name;
        out.scalars["n"] = static_cast<double>(s.count);
        out.scalars["nbins"] = static_cast<double>(h.counts.size());
        out.scalars["bin_width"] = h.bin_width;
        out.scalars["mean"] = s.mean;
        out.scalars["stddev"] = s.stddev;

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Frequency Distribution";
        tbl.headers = {"Lower", "Upper", "Midpoint", "Frequency", "Rel. Freq. (%)", "Cum. Freq. (%)"};
        for (std::size_t i = 0; i < h.counts.size(); ++i) {
            tbl.rows.push_back({h.edges[i], h.edges[i + 1], h.midpoints[i],
                                static_cast<std::int64_t>(h.counts[i]),
                                100.0 * h.rel_freq[i], 100.0 * h.cum_freq[i]});
        }
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = "Histogram of " + col->name;
        p.kind = PlotKind::Histogram;
        p.x_label = col->name;
        p.y_label = "Frequency";
        PlotSeries bars;
        bars.name = col->name;
        bars.kind = PlotKind::Histogram;
        bars.x = h.midpoints;
        bars.y.reserve(h.counts.size());
        for (std::size_t c : h.counts) bars.y.push_back(static_cast<double>(c));
        bars.color = palette_color(0);
        p.series.push_back(std::move(bars));

        const double scale = static_cast<double>(s.count) * h.bin_width;
        if (req.option_bool("show_kde", true)) {
            auto kde = st::math::compute_kde(col->values, 96);
            PlotSeries ks;
            ks.name = "KDE";
            ks.kind = PlotKind::Line;
            ks.show_markers = false;
            ks.show_line = true;
            ks.color = "#16A34A";
            ks.x = kde.x;
            for (double d : kde.density) ks.y.push_back(d * scale);
            p.series.push_back(std::move(ks));
        }
        if (req.option_bool("show_normal", true) && s.stddev > 0.0) {
            PlotSeries ns;
            ns.name = "Normal Fit";
            ns.kind = PlotKind::Line;
            ns.show_markers = false;
            ns.show_line = true;
            ns.line_style = "dash";
            ns.color = "#DC2626";
            for (int i = 0; i < 80; ++i) {
                const double xv = h.edges.front() + (h.edges.back() - h.edges.front()) * static_cast<double>(i) / 79.0;
                ns.x.push_back(xv);
                ns.y.push_back(st::math::normal_pdf(xv, s.mean, s.stddev) * scale);
            }
            p.series.push_back(std::move(ns));
        }
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Histogram of " + col->name + " with " + std::to_string(h.counts.size()) +
                               " bins (mean = " + fmt_num(s.mean, 4) + ", SD = " + fmt_num(s.stddev, 4) + ").";
        return out;
    }
};

// ============================================================================
// 6. MBOXPLOT — Multiple Box-and-Whisker Plot
// ============================================================================
class MboxPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MBOXPLOT", "Multiple Box-and-Whisker Plot", "Plot/Exploratory Plots/Multiple Box-and-Whisker Plot", "Plot",
                         "Side-by-side box-and-whisker plots comparing multiple variables or groups.",
                         {"boxplot", "whisker", "compare"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Columns", InputKind::NumericColumnList, true, "One or more numeric columns", {}},
            {"Group", "Group Column", InputKind::AnyColumn, false, "Optional grouping column (when single Data column)", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Five-Number Summary", OutputKind::Table, true, {}},
            {"plot", "Multiple Box-and-Whisker Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto group_name = pick_input(req, {"Group", "Factor", "Code"});
        const auto data_list = pick_input_list(req, {"Data", "Columns"});
        std::size_t missing = 0;
        std::vector<std::pair<std::string, std::vector<double>>> sets;
        if (!group_name.empty() && data_list.size() == 1) {
            auto gd = get_grouped_numeric(db, req, data_list[0], group_name);
            if (!gd) return gd.error();
            missing = gd->missing_count;
            for (const auto& k : gd->order) sets.emplace_back(k, gd->groups.at(k));
        } else {
            for (const auto& cn : data_list) {
                auto col = get_numeric_col(db, req, cn);
                if (!col) return col.error();
                missing += col->missing_count;
                if (!col->values.empty()) sets.emplace_back(col->name, col->values);
            }
        }
        if (sets.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid series for boxplot.");

        ProcedureOutput out;
        out.procedure_id = "MBOXPLOT";
        note_dropped(out, missing);
        out.title = "Multiple Box-and-Whisker Plot";
        out.scalars["n_groups"] = static_cast<double>(sets.size());

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Group Five-Number Summaries";
        tbl.headers = {"Group", "n", "Min", "Q1", "Median", "Mean", "Q3", "Max", "IQR"};
        PlotSpec p;
        p.key = "plot";
        p.title = "Multiple Box-and-Whisker Plot";
        p.kind = PlotKind::BoxWhisker;
        p.x_label = "Group";
        p.y_label = "Value";
        PlotSeries box;
        box.name = "Boxes";
        box.kind = PlotKind::BoxWhisker;
        box.color = palette_color(0);
        auto outside = make_outside_series();

        for (std::size_t i = 0; i < sets.size(); ++i) {
            const auto s = st::math::compute_summary_stats(sets[i].second);
            tbl.rows.push_back({sets[i].first, static_cast<std::int64_t>(s.count),
                                s.minimum, s.q1, s.median, s.mean, s.q3, s.maximum, s.iqr});
            append_box_point(box, outside, static_cast<double>(i + 1), sets[i].first, sets[i].second);
        }
        p.series.push_back(std::move(box));
        if (!outside.x.empty()) p.series.push_back(std::move(outside));
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Box-and-whisker comparison across " + std::to_string(sets.size()) + " group(s).";
        return out;
    }
};

// ============================================================================
// 7. DIAMONDPLOT & 8. MDIAMONDPLOT — Diamond Plots (Mean + CI Diamond)
// ============================================================================
class DiamondPlotProc final : public IProcedure {
public:
    explicit DiamondPlotProc(bool multi) : multi_(multi) {}
    ProcedureMetadata metadata() const override {
        if (multi_) {
            return make_meta("MDIAMONDPLOT", "Multiple Diamond Plot", "Plot/Exploratory Plots/Multiple Diamond Plot", "Plot",
                             "Side-by-side confidence interval diamonds for means across groups or variables.",
                             {"diamond", "ci", "means"});
        }
        return make_meta("DIAMONDPLOT", "Diamond Plot", "Plot/Exploratory Plots/Diamond Plot", "Plot",
                         "Single-sample plot displaying individual observations with a mean confidence diamond.",
                         {"diamond", "ci", "mean"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        if (multi_) {
            return {
                {"Data", "Data Columns", InputKind::NumericColumnList, true, "One or more numeric columns", {}},
                {"Group", "Group Column", InputKind::AnyColumn, false, "Optional grouping column", {}}
            };
        }
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric variable", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {{"confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {}, "Mean CI level"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Means and Confidence Intervals", OutputKind::Table, true, {}},
            {"plot", multi_ ? "Multiple Diamond Plot" : "Diamond Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto conf_r = confidence_level(req);
        if (!conf_r) return conf_r.error();
        const double conf = *conf_r;
        std::size_t missing = 0;
        std::vector<std::pair<std::string, std::vector<double>>> sets;
        if (multi_) {
            const auto gname = pick_input(req, {"Group", "Factor"});
            const auto dlist = pick_input_list(req, {"Data", "Columns"});
            if (!gname.empty() && dlist.size() == 1) {
                auto gd = get_grouped_numeric(db, req, dlist[0], gname);
                if (!gd) return gd.error();
                missing = gd->missing_count;
                for (const auto& k : gd->order) sets.emplace_back(k, gd->groups.at(k));
            } else {
                for (const auto& cn : dlist) {
                    auto c = get_numeric_col(db, req, cn);
                    if (!c) return c.error();
                    missing += c->missing_count;
                    if (!c->values.empty()) sets.emplace_back(c->name, c->values);
                }
            }
        } else {
            auto c = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
            if (!c) return c.error();
            missing = c->missing_count;
            if (!c->values.empty()) sets.emplace_back(c->name, c->values);
        }
        if (sets.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid data for diamond plot.");

        ProcedureOutput out;
        out.procedure_id = multi_ ? "MDIAMONDPLOT" : "DIAMONDPLOT";
        note_dropped(out, missing);
        out.title = multi_ ? "Multiple Diamond Plot" : ("Diamond Plot: " + sets[0].first);
        out.scalars["n_groups"] = static_cast<double>(sets.size());

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Mean Confidence Diamonds (" + fmt_num(conf * 100.0, 4) + "%)";
        tbl.headers = {"Group", "n", "Mean", "Std. Dev.", "Lower CI", "Upper CI"};

        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.kind = PlotKind::ErrorBar;
        p.x_label = "Group";
        p.y_label = "Value";

        PlotSeries eb;
        eb.name = "Mean & CI";
        eb.kind = PlotKind::ErrorBar;
        eb.color = palette_color(0);

        PlotSeries raw_pts;
        raw_pts.name = "Observations";
        raw_pts.kind = PlotKind::Scatter;
        raw_pts.color = "#64748B";
        raw_pts.marker_size = 4.0;

        for (std::size_t i = 0; i < sets.size(); ++i) {
            const auto s = st::math::compute_summary_stats(sets[i].second);
            const double hw = mean_ci_hw(s, conf);
            const double pos = static_cast<double>(i + 1);
            if (s.count < 2) out.warnings.push_back("'" + sets[i].first + "' has a single value: no confidence interval.");
            tbl.rows.push_back({sets[i].first, static_cast<std::int64_t>(s.count),
                                s.mean, s.count < 2 ? kNaN : s.stddev, s.mean - hw, s.mean + hw});
            if (s.count >= 2) {
                eb.x.push_back(pos);
                eb.y.push_back(s.mean);
                eb.lower.push_back(s.mean - hw);
                eb.upper.push_back(s.mean + hw);
                eb.labels.push_back(sets[i].first);
            }
            if (i == 0) {
                out.scalars["mean"] = s.mean;
                out.scalars["ci_lower"] = s.mean - hw;
                out.scalars["ci_upper"] = s.mean + hw;
            }
            for (std::size_t r = 0; r < sets[i].second.size(); ++r) {
                raw_pts.x.push_back(pos + 0.12 * std::sin(static_cast<double>(r) * 1.91));
                raw_pts.y.push_back(sets[i].second[r]);
            }
        }
        p.series.push_back(std::move(raw_pts));
        p.series.push_back(std::move(eb));
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = out.title + " with " + fmt_num(conf * 100.0, 4) + "% mean confidence diamonds.";
        return out;
    }
private:
    bool multi_;
};

// ============================================================================
// 9. DOTDIAGRAM & 10. MDOTDIAGRAM — Dot Diagrams
// ============================================================================
class DotDiagramProc final : public IProcedure {
public:
    explicit DotDiagramProc(bool multi) : multi_(multi) {}
    ProcedureMetadata metadata() const override {
        if (multi_) {
            return make_meta("MDOTDIAGRAM", "Multiple Dot Diagram", "Plot/Exploratory Plots/Multiple Dot Diagram", "Plot",
                             "Stacked dot diagrams comparing multiple numeric variables or groups.",
                             {"dotplot", "stacked", "compare"});
        }
        return make_meta("DOTDIAGRAM", "Dot Diagram", "Plot/Exploratory Plots/Dot Diagram", "Plot",
                         "Wilkinson-style stacked dot diagram showing individual observations.",
                         {"dotplot", "distribution"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        if (multi_) {
            return {
                {"Data", "Data Columns", InputKind::NumericColumnList, true, "Numeric columns", {}},
                {"Group", "Group Column", InputKind::AnyColumn, false, "Optional grouping column", {}}
            };
        }
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric variable", {}}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary", OutputKind::Table, true, {}},
            {"plot", multi_ ? "Multiple Dot Diagram" : "Dot Diagram", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        std::size_t missing = 0;
        std::vector<std::pair<std::string, std::vector<double>>> sets;
        if (multi_) {
            const auto gname = pick_input(req, {"Group", "Factor"});
            const auto dlist = pick_input_list(req, {"Data", "Columns"});
            if (!gname.empty() && dlist.size() == 1) {
                auto gd = get_grouped_numeric(db, req, dlist[0], gname);
                if (!gd) return gd.error();
                missing = gd->missing_count;
                for (const auto& k : gd->order) sets.emplace_back(k, gd->groups.at(k));
            } else {
                for (const auto& cn : dlist) {
                    auto c = get_numeric_col(db, req, cn);
                    if (!c) return c.error();
                    missing += c->missing_count;
                    if (!c->values.empty()) sets.emplace_back(c->name, c->values);
                }
            }
        } else {
            auto c = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
            if (!c) return c.error();
            missing = c->missing_count;
            if (!c->values.empty()) sets.emplace_back(c->name, c->values);
        }
        if (sets.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No numeric data.");

        // Global bin width from pooled range.
        double gmin = std::numeric_limits<double>::infinity();
        double gmax = -std::numeric_limits<double>::infinity();
        for (const auto& [name, vals] : sets) {
            (void)name;
            for (double v : vals) {
                gmin = std::min(gmin, v);
                gmax = std::max(gmax, v);
            }
        }
        const double bw = gmax > gmin ? (gmax - gmin) / 30.0 : 1.0;

        ProcedureOutput out;
        out.procedure_id = multi_ ? "MDOTDIAGRAM" : "DOTDIAGRAM";
        note_dropped(out, missing);
        out.title = multi_ ? "Multiple Dot Diagram" : ("Dot Diagram: " + sets[0].first);
        out.scalars["n_groups"] = static_cast<double>(sets.size());

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Group Summary";
        tbl.headers = {"Group", "n", "Mean", "Median", "Std. Dev."};

        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.kind = PlotKind::Scatter;
        p.x_label = "Value";
        p.y_label = multi_ ? "Group / Stack" : "Count";

        for (std::size_t g = 0; g < sets.size(); ++g) {
            const auto s = st::math::compute_summary_stats(sets[g].second);
            tbl.rows.push_back({sets[g].first, static_cast<std::int64_t>(s.count), s.mean, s.median, s.stddev});
            std::map<int, int> bin_counts;
            PlotSeries ser;
            ser.name = sets[g].first;
            ser.kind = PlotKind::Scatter;
            ser.color = palette_color(g);
            for (double v : sets[g].second) {
                const int b = static_cast<int>(std::floor((v - gmin) / bw));
                const int stack = ++bin_counts[b];
                ser.x.push_back(gmin + (static_cast<double>(b) + 0.5) * bw);
                ser.y.push_back(multi_ ? (static_cast<double>(g) + 0.08 * static_cast<double>(stack - 1))
                                       : static_cast<double>(stack));
            }
            p.series.push_back(std::move(ser));
        }
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = out.title + " for " + std::to_string(sets.size()) + " group(s).";
        return out;
    }
private:
    bool multi_;
};

// ============================================================================
// 11. VIOLINPLOT — Violin Plot Statlet
// ============================================================================
class ViolinPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("VIOLINPLOT", "Violin Plot", "Statlets/One-Variable/Violin Plot", "Statlets",
                         "Mirrored kernel density estimate combined with quartile markers.",
                         {"violin", "kde", "density"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric variable", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {{"bandwidth_scale", "Bandwidth Scale", OptionKind::Double, 1.0, 0.1, 5.0, true, {}, "KDE bandwidth multiplier"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary Statistics", OutputKind::Table, true, {}},
            {"plot", "Violin Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        if (col->values.size() < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 3 observations.");
        const auto s = st::math::compute_summary_stats(col->values);
        if (is_constant(col->values)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "All values are identical; a density cannot be estimated.");
        }
        const double bw_scale = req.option_double("bandwidth_scale", 1.0);
        if (!(bw_scale > 0.0)) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Bandwidth scale must be positive.");
        auto kde0 = st::math::compute_kde(col->values, 96);
        auto kde = st::math::compute_kde(col->values, 96, kde0.bandwidth * bw_scale);

        ProcedureOutput out;
        out.procedure_id = "VIOLINPLOT";
        out.title = "Violin Plot: " + col->name;
        out.scalars["n"] = static_cast<double>(s.count);
        out.scalars["median"] = s.median;
        out.scalars["iqr"] = s.iqr;
        out.scalars["bandwidth"] = kde.bandwidth;

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Distribution Summary";
        tbl.headers = {"Statistic", "Value"};
        tbl.rows = {
            {"Count", static_cast<std::int64_t>(s.count)},
            {"Mean", s.mean}, {"Median", s.median}, {"Q1", s.q1}, {"Q3", s.q3},
            {"IQR", s.iqr}, {"Std. Dev.", s.stddev}, {"KDE Bandwidth", kde.bandwidth}
        };
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = "Violin Plot: " + col->name;
        p.kind = PlotKind::Violin;
        p.x_label = col->name;
        p.y_label = "Value";
        PlotSeries v;
        v.name = col->name;
        v.kind = PlotKind::Violin;
        v.x = kde.x;
        v.y = kde.density;
        v.lower = {s.q1};
        v.upper = {s.q3};
        v.extra = {s.median};
        double lo = s.q1, hi = s.q3;
        whisker_ends(col->values, s.q1, s.q3, lo, hi);
        v.size = {lo};
        v.z = {hi};
        v.color = palette_color(0);
        p.series.push_back(std::move(v));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Violin plot for " + col->name + " (median = " + fmt_num(s.median, 4) +
                               ", IQR = " + fmt_num(s.iqr, 4) + ").";
        return out;
    }
};

// ============================================================================
// 12. PIECHART — Pie Chart
// ============================================================================
class PieChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("PIECHART", "Pie Chart", "Plot/Business Charts/Pie Chart", "Plot",
                         "Proportional pie chart summarizing category counts or summed numeric values.",
                         {"pie", "category", "proportion"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Category", "Category Column", InputKind::AnyColumn, true, "Category labels", {}},
            {"Count", "Weights / Values", InputKind::NumericColumn, false, "Optional numeric weights", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Category Proportions", OutputKind::Table, true, {}},
            {"plot", "Pie Chart", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto cat = get_category_col(db, req, pick_input(req, {"Category", "Data", "Labels", "Group"}));
        if (!cat) return cat.error();
        if (cat->values.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No category data.");

        const auto wc_r = resolve_optional(db, req, {"Count", "Weights", "Values", "Frequency"});
        if (!wc_r) return wc_r.error();
        const st::model::Column* wc = *wc_r;

        auto w = weigh_categories(*cat, wc);
        if (!w) return w.error();
        auto& totals = w->totals;
        const auto& order = w->order;
        const double grand = w->grand;

        ProcedureOutput out;
        out.procedure_id = "PIECHART";
        note_dropped(out, w->dropped);
        out.title = "Pie Chart: " + cat->name;
        out.scalars["n_categories"] = static_cast<double>(order.size());
        out.scalars["total"] = grand;

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Category Breakdown";
        tbl.headers = {"Category", "Value", "Percent (%)"};

        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.kind = PlotKind::Pie;
        PlotSeries ser;
        ser.name = cat->name;
        ser.kind = PlotKind::Pie;
        for (std::size_t i = 0; i < order.size(); ++i) {
            const double val = totals[order[i]];
            const double pct = 100.0 * val / grand;
            tbl.rows.push_back({order[i], val, pct});
            ser.x.push_back(static_cast<double>(i + 1));
            ser.y.push_back(val);
            ser.labels.push_back(order[i]);
        }
        p.series.push_back(std::move(ser));
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Pie chart across " + std::to_string(order.size()) + " categories (total = " + fmt_num(grand, 5) + ").";
        return out;
    }
};

// ============================================================================
// 13. MBARCHART — Multiple Bar Chart
// ============================================================================
class MbarChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MBARCHART", "Multiple Bar Chart", "Plot/Business Charts/Multiple Bar Chart", "Plot",
                         "Grouped or stacked bar chart comparing multiple numeric variables across categories.",
                         {"bar", "grouped", "stacked"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Columns", InputKind::NumericColumnList, true, "Series columns to plot", {}},
            {"Labels", "Category Labels", InputKind::AnyColumn, false, "Optional category label column", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"stacked", "Stacked Bars", OptionKind::Bool, false, 0, 0, false, {}, "Stack bars instead of grouping"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Bar Values", OutputKind::Table, true, {}},
            {"plot", "Multiple Bar Chart", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto dlist = pick_input_list(req, {"Data", "Columns", "Y"});
        auto mn = get_multi_numeric(db, req, dlist);
        if (!mn) return mn.error();
        if (mn->row_indices.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No complete rows.");

        std::vector<std::string> labels;
        const auto lc_r = resolve_optional(db, req, {"Labels", "Category", "X"});
        if (!lc_r) return lc_r.error();
        const st::model::Column* lc = *lc_r;
        for (std::size_t i = 0; i < mn->row_indices.size(); ++i) {
            labels.push_back(lc ? lc->as_string(mn->row_indices[i]) : std::to_string(i + 1));
        }

        ProcedureOutput out;
        out.procedure_id = "MBARCHART";
        out.title = "Multiple Bar Chart";
        out.scalars["n_categories"] = static_cast<double>(labels.size());
        out.scalars["n_series"] = static_cast<double>(mn->cols.size());

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Series Data";
        tbl.headers.push_back("Category");
        for (const auto& name : mn->names) tbl.headers.push_back(name);
        for (std::size_t r = 0; r < labels.size(); ++r) {
            std::vector<CellValue> row;
            row.push_back(labels[r]);
            for (std::size_t j = 0; j < mn->cols.size(); ++j) row.push_back(mn->cols[j][r]);
            tbl.rows.push_back(std::move(row));
        }
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = req.option_bool("stacked", false) ? "Multiple Bar Chart (Stacked)" : "Multiple Bar Chart";
        p.kind = PlotKind::Bar;
        p.x_label = lc ? lc->name : "Category";
        p.y_label = "Value";
        for (std::size_t j = 0; j < mn->cols.size(); ++j) {
            PlotSeries s;
            s.name = mn->names[j];
            s.kind = PlotKind::Bar;
            s.y = mn->cols[j];
            s.labels = labels;
            for (std::size_t r = 0; r < labels.size(); ++r) s.x.push_back(static_cast<double>(r + 1));
            s.color = palette_color(j);
            p.series.push_back(std::move(s));
        }
        if (req.option_bool("stacked", false)) stack_from_zero(p.series);
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Multiple bar chart with " + std::to_string(mn->cols.size()) +
                               " series across " + std::to_string(labels.size()) + " categories.";
        return out;
    }
};

// ============================================================================
// 14. QUANTILEPLOT — Quantile Plot
// ============================================================================
class QuantilePlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("QUANTILEPLOT", "Quantile Plot", "Plot/Exploratory Plots/Quantile Plot", "Plot",
                         "Empirical quantile function plot showing sorted values against plotting positions.",
                         {"quantile", "ecdf", "percentiles"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric variable", {}}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Key Quantiles", OutputKind::Table, true, {}},
            {"plot", "Quantile Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        const auto sorted = st::math::clean_and_sort(col->values);
        const std::size_t n = sorted.size();
        if (n < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 2 observations.");

        ProcedureOutput out;
        out.procedure_id = "QUANTILEPLOT";
        out.title = "Quantile Plot: " + col->name;
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["median"] = st::math::percentile_sorted(sorted, 50.0);

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Empirical Quantiles";
        tbl.headers = {"Percentile (%)", "Value"};
        for (double pct : {1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 99.0}) {
            tbl.rows.push_back({pct, st::math::percentile_sorted(sorted, pct)});
        }
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.kind = PlotKind::QuantilePlot;
        p.x_label = "Cumulative Proportion";
        p.y_label = col->name;
        PlotSeries ser;
        ser.name = col->name;
        ser.kind = PlotKind::QuantilePlot;
        ser.show_line = true;
        ser.color = palette_color(0);
        for (std::size_t i = 0; i < n; ++i) {
            ser.x.push_back((static_cast<double>(i) + 0.5) / static_cast<double>(n));
            ser.y.push_back(sorted[i]);
        }
        p.series.push_back(std::move(ser));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Empirical quantile plot for " + col->name + " (n = " + std::to_string(n) + ").";
        return out;
    }
};

// ============================================================================
// 15. NORMALPLOT & 16. PROBPLOT — Probability Plots
// ============================================================================
class ProbPlotProc final : public IProcedure {
public:
    explicit ProbPlotProc(bool normal_only) : normal_only_(normal_only) {}
    ProcedureMetadata metadata() const override {
        if (normal_only_) {
            return make_meta("NORMALPLOT", "Normal Probability Plot", "Plot/Exploratory Plots/Normal Probability Plot", "Plot",
                             "Normal Q-Q probability plot with Shapiro-Wilk and Anderson-Darling normality tests.",
                             {"normal", "qq", "probability"});
        }
        return make_meta("PROBPLOT", "Probability Plots", "Plot/Exploratory Plots/Probability Plots", "Plot",
                         "Parametric probability plot supporting Normal, Lognormal, Weibull, Gamma, Exponential, and more.",
                         {"probability", "qq", "fit"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Data", InputKind::NumericColumn, true, "Numeric variable", {}}};
    }
    std::vector<OptionSpec> options() const override {
        if (normal_only_) return {};
        return {{"distribution", "Distribution", OptionKind::Enum, "Normal", 0, 0, false,
                 {"Normal", "Lognormal", "Exponential", "Weibull", "Gamma", "Logistic", "ExtremeValue"},
                 "Reference distribution"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Fit & Normality Summary", OutputKind::Table, true, {}},
            {"plot", normal_only_ ? "Normal Probability Plot" : "Probability Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "X", "Y"}));
        if (!col) return col.error();
        const auto sorted = st::math::clean_and_sort(col->values);
        const std::size_t n = sorted.size();
        if (n < 3) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need at least 3 observations.");

        const auto dist_r = parse_dist_kind(normal_only_ ? "Normal" : req.option_str("distribution", "Normal"));
        if (!dist_r) return dist_r.error();
        const auto dist = *dist_r;
        if (is_constant(sorted)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "All values are identical; no distribution can be fitted.");
        }
        auto fit = st::math::fit_distribution(dist, sorted);
        if (!fit) return fit.error();

        ProcedureOutput out;
        out.procedure_id = normal_only_ ? "NORMALPLOT" : "PROBPLOT";
        out.title = dist_kind_label(dist) + " Probability Plot: " + col->name;
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["ks_stat"] = fit->ks_stat;
        out.scalars["ks_pvalue"] = fit->ks_pvalue;
        out.scalars["ad_stat"] = fit->ad_stat;

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Distribution Fit Diagnostics";
        tbl.headers = {"Item", "Value"};
        tbl.rows.push_back({"Distribution", dist_kind_label(dist)});
        tbl.rows.push_back({"Count", static_cast<std::int64_t>(n)});
        for (std::size_t i = 0; i < fit->params.size() && i < fit->param_names.size(); ++i) {
            tbl.rows.push_back({fit->param_names[i], fit->params[i]});
        }
        tbl.rows.push_back({"KS Statistic", fit->ks_stat});
        tbl.rows.push_back({"KS p-value (upper bound)", fit->ks_pvalue});
        tbl.rows.push_back({"Anderson-Darling A^2", fit->ad_stat});
        if (dist == st::math::DistKind::Normal) {
            const auto nt = normality_tests(sorted);
            tbl.rows.push_back({"Shapiro-Wilk W", nt.w});
            tbl.rows.push_back({"Shapiro-Wilk p-value", nt.w_p});
            tbl.rows.push_back({"AD* p-value", nt.a2_p});
            out.scalars["shapiro_w"] = nt.w;
            out.scalars["shapiro_pvalue"] = nt.w_p;
            out.scalars["ad_pvalue"] = nt.a2_p;
            if (!nt.note.empty()) out.warnings.push_back(nt.note);
        }
        tbl.footnotes.push_back("The KS p-value ignores that the parameters were estimated from the same data, so it is too large; "
                                "treat it as an upper bound.");
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.kind = PlotKind::ProbabilityPlot;
        p.x_label = "Observed " + col->name;
        p.y_label = "Theoretical Quantile (" + dist_kind_label(dist) + ")";
        PlotSeries pts;
        pts.name = "Observations";
        pts.kind = PlotKind::ProbabilityPlot;
        pts.color = palette_color(0);
        for (std::size_t i = 0; i < n; ++i) {
            const double prob = (static_cast<double>(i) + 0.375) / (static_cast<double>(n) + 0.25);
            pts.x.push_back(sorted[i]);
            pts.y.push_back(st::math::dist_quantile(dist, prob, fit->params));
        }
        PlotSeries ref;
        ref.name = "Reference Line";
        ref.kind = PlotKind::Line;
        ref.show_markers = false;
        ref.show_line = true;
        ref.color = "#DC2626";
        ref.x = {sorted.front(), sorted.back()};
        ref.y = {sorted.front(), sorted.back()};
        p.series.push_back(std::move(pts));
        p.series.push_back(std::move(ref));
        out.plots.push_back(std::move(p));
        out.analysis_summary = out.title + " (KS = " + fmt_num(fit->ks_stat, 4) +
                               ", p <= " + fmt_num(fit->ks_pvalue, 4) + ").";
        return out;
    }

private:
    bool normal_only_;
};

// ============================================================================
// 17. PARETO — Dynamic Pareto Chart
// ============================================================================
class ParetoProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        auto meta = make_meta("PARETO", "Dynamic Pareto Chart", "Plot/Business Charts/Dynamic Pareto Chart", "Plot",
                         "Sorted category frequency bar chart with cumulative percentage Pareto curve.",
                         {"pareto", "80-20", "quality"});
        meta.aliases.push_back("PARETOCHART");
        return meta;
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Category", "Category Column", InputKind::AnyColumn, true, "Defect / category labels", {}},
            {"Count", "Counts", InputKind::NumericColumn, false, "Optional frequency counts", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Pareto Table", OutputKind::Table, true, {}},
            {"plot", "Pareto Chart", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto cat = get_category_col(db, req, pick_input(req, {"Category", "Data", "Labels"}));
        if (!cat) return cat.error();
        const auto cc_r = resolve_optional(db, req, {"Count", "Counts", "Frequencies", "Values"});
        if (!cc_r) return cc_r.error();
        const st::model::Column* cc = *cc_r;

        auto w = weigh_categories(*cat, cc);
        if (!w) return w.error();
        const double total = w->grand;
        std::vector<std::pair<std::string, double>> sorted;
        for (const auto& k : w->order) sorted.emplace_back(k, w->totals.at(k));
        std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        });

        ProcedureOutput out;
        out.procedure_id = "PARETO";
        note_dropped(out, w->dropped);
        out.title = "Pareto Chart: " + cat->name;
        out.scalars["n_categories"] = static_cast<double>(sorted.size());
        out.scalars["num_categories"] = static_cast<double>(sorted.size());
        out.scalars["top_category_pct"] = 100.0 * sorted.front().second / total;
        out.scalars["total"] = total;
        out.scalars["top_pct"] = 100.0 * sorted.front().second / total;

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Pareto Analysis Table";
        tbl.headers = {"Rank", "Category", "Count", "Percent (%)", "Cum. Count", "Cum. Percent (%)"};
        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.kind = PlotKind::Pareto;
        p.x_label = cat->name;
        p.y_label = "Count";
        PlotSeries bars;
        bars.name = "Count";
        bars.kind = PlotKind::Bar;
        bars.color = palette_color(0);
        PlotSeries cum;
        cum.name = "Cumulative %";
        cum.kind = PlotKind::Line;
        cum.show_line = true;
        cum.color = "#DC2626";

        double running = 0.0;
        for (std::size_t i = 0; i < sorted.size(); ++i) {
            running += sorted[i].second;
            const double pct = 100.0 * sorted[i].second / total;
            const double cpct = 100.0 * running / total;
            tbl.rows.push_back({static_cast<std::int64_t>(i + 1), sorted[i].first,
                                sorted[i].second, pct, running, cpct});
            bars.x.push_back(static_cast<double>(i + 1));
            bars.y.push_back(sorted[i].second);
            bars.labels.push_back(sorted[i].first);
            cum.x.push_back(static_cast<double>(i + 1));
            cum.y.push_back(cpct);
        }
        p.series.push_back(std::move(bars));
        p.series.push_back(std::move(cum));
        p.ref_lines.push_back({true, 80.0, "80%", "#16A34A", "dash"});
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Pareto chart: top category '" + sorted.front().first + "' accounts for " +
                               fmt_num(out.scalars["top_pct"], 4) + "% of total.";
        return out;
    }
};

// ============================================================================
// 18. MATRIXPLOT — Matrix Plot (Pairwise Correlation Matrix)
// ============================================================================
class MatrixPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("MATRIXPLOT", "Matrix Plot", "Plot/Multivariate/Matrix Plot", "Plot",
                         "Pairwise scatterplot/correlation matrix across multiple numeric variables.",
                         {"matrix", "pairs", "correlation"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Variables", InputKind::NumericColumnList, true, "Two or more numeric columns", {}}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"corr", "Correlation Matrix", OutputKind::Table, true, {}},
            {"plot", "Correlation Heat Map", OutputKind::Plot, true, {}},
            {"scatter", "Scatterplot Matrix", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, pick_input_list(req, {"Data", "Columns", "Variables"}));
        if (!mn) return mn.error();
        const std::size_t k = mn->cols.size();
        const std::size_t n = mn->row_indices.size();
        if (k < 2 || n < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=2 variables and >=2 complete rows.");

        Eigen::MatrixXd M(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
        for (std::size_t j = 0; j < k; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                M(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = mn->cols[j][i];
            }
        }
        const auto R = st::math::correlation_matrix(M);

        ProcedureOutput out;
        out.procedure_id = "MATRIXPLOT";
        out.title = "Matrix Plot";
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["k"] = static_cast<double>(k);

        TableOutput tbl;
        tbl.key = "corr";
        tbl.title = "Pearson Correlation Matrix";
        tbl.headers.push_back("Variable");
        for (const auto& name : mn->names) tbl.headers.push_back(name);

        PlotSpec p;
        p.key = "plot";
        p.title = "Correlation Matrix Plot";
        p.kind = PlotKind::Heatmap;
        p.row_labels = mn->names;
        p.col_labels = mn->names;
        p.matrix.assign(k, std::vector<double>(k, 0.0));
        for (std::size_t r = 0; r < k; ++r) {
            std::vector<CellValue> row;
            row.push_back(mn->names[r]);
            for (std::size_t c = 0; c < k; ++c) {
                const bool defined = !is_constant(mn->cols[r]) && !is_constant(mn->cols[c]);
                const double val = !defined ? kNaN : (r == c ? 1.0 : R(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)));
                row.push_back(val);
                p.matrix[r][c] = val;
            }
            tbl.rows.push_back(std::move(row));
        }
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.plots.push_back(scatter_matrix(*mn, out.warnings));
        out.analysis_summary = "Pairwise matrix plot for " + std::to_string(k) + " variables (n = " + std::to_string(n) + ").";
        return out;
    }

private:
    // k x k cells of size 1, each holding one scatterplot scaled to 90% of the cell; names on the diagonal.
    static PlotSpec scatter_matrix(const MultiNum& mn, std::vector<std::string>& warnings) {
        constexpr std::size_t kMaxVars = 12;
        constexpr std::size_t kMaxPoints = 1000;
        const std::size_t k = std::min(mn.cols.size(), kMaxVars);
        const std::size_t n = mn.row_indices.size();
        const std::size_t step = n > kMaxPoints ? (n + kMaxPoints - 1) / kMaxPoints : 1;
        if (k < mn.cols.size()) {
            warnings.push_back("The scatterplot matrix shows the first " + std::to_string(k) + " of " +
                               std::to_string(mn.cols.size()) + " variables.");
        }
        if (step > 1) {
            warnings.push_back("The scatterplot matrix shows every " + std::to_string(step) + "th row of " + std::to_string(n) + ".");
        }
        std::vector<st::math::SummaryStats> st_v;
        for (std::size_t j = 0; j < k; ++j) st_v.push_back(st::math::compute_summary_stats(mn.cols[j]));
        auto scaled = [&](std::size_t j, std::size_t i) {
            const double span = st_v[j].range > 0.0 ? st_v[j].range : 1.0;
            return st_v[j].range > 0.0 ? 0.05 + 0.9 * (mn.cols[j][i] - st_v[j].minimum) / span : 0.5;
        };
        PlotSpec p;
        p.key = "scatter";
        p.title = "Scatterplot Matrix";
        p.kind = PlotKind::Diagram;
        p.show_legend = false;
        PlotSeries names;
        names.name = "Variables";
        names.kind = PlotKind::Scatter;
        names.show_markers = false;
        for (std::size_t r = 0; r < k; ++r) {
            for (std::size_t c = 0; c < k; ++c) {
                const double x0 = static_cast<double>(c), y0 = static_cast<double>(k - 1 - r);
                PlotSeries frame;
                frame.kind = PlotKind::Line;
                frame.show_line = true;
                frame.show_markers = false;
                frame.color = "#94A3B8";
                frame.line_width = 1.0;
                frame.x = {x0, x0 + 1.0, x0 + 1.0, x0, x0};
                frame.y = {y0, y0, y0 + 1.0, y0 + 1.0, y0};
                p.series.push_back(std::move(frame));
                if (r == c) {
                    names.x.push_back(x0 + 0.5);
                    names.y.push_back(y0 + 0.5);
                    names.labels.push_back(mn.names[r]);
                    continue;
                }
                PlotSeries pts;
                pts.name = mn.names[r] + " vs " + mn.names[c];
                pts.kind = PlotKind::Scatter;
                pts.marker_size = 3.0;
                pts.color = palette_color(0);
                for (std::size_t i = 0; i < n; i += step) {
                    pts.x.push_back(x0 + scaled(c, i));
                    pts.y.push_back(y0 + scaled(r, i));
                }
                p.series.push_back(std::move(pts));
            }
        }
        p.series.push_back(std::move(names));
        return p;
    }
};

// ============================================================================
// 19. HEATMAP — Heat Map
// ============================================================================
class HeatMapProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("HEATMAP", "Heat Map", "Plot/Multivariate/Heat Map", "Plot",
                         "Color-coded matrix heat map of numeric columns or standardized values.",
                         {"heatmap", "matrix", "intensity"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Columns", InputKind::NumericColumnList, true, "Matrix columns", {}},
            {"Labels", "Row Labels", InputKind::AnyColumn, false, "Optional row labels", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"standardize", "Standardize Columns (Z-score)", OptionKind::Bool, false, 0, 0, false, {}, "Scale each column to mean 0, SD 1"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Matrix Summary", OutputKind::Table, true, {}},
            {"plot", "Heat Map", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, pick_input_list(req, {"Data", "Columns"}));
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        const std::size_t k = mn->cols.size();
        if (n == 0 || k == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No data for heat map.");

        const bool stdz = req.option_bool("standardize", false);
        const auto lc_r = resolve_optional(db, req, {"Labels", "RowLabels"});
        if (!lc_r) return lc_r.error();
        const st::model::Column* lc = *lc_r;

        PlotSpec p;
        p.key = "plot";
        p.title = stdz ? "Standardized Heat Map" : "Heat Map";
        p.kind = PlotKind::Heatmap;
        p.col_labels = mn->names;
        p.matrix.assign(n, std::vector<double>(k, 0.0));

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Column Summary";
        tbl.headers = {"Column", "Min", "Mean", "Max", "Std. Dev."};
        for (std::size_t j = 0; j < k; ++j) {
            const auto s = st::math::compute_summary_stats(mn->cols[j]);
            tbl.rows.push_back({mn->names[j], s.minimum, s.mean, s.maximum, s.stddev});
            for (std::size_t i = 0; i < n; ++i) {
                p.matrix[i][j] = !stdz ? mn->cols[j][i] : (s.stddev > 0.0 ? (mn->cols[j][i] - s.mean) / s.stddev : kNaN);
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            p.row_labels.push_back(lc ? lc->as_string(mn->row_indices[i]) : ("R" + std::to_string(i + 1)));
        }

        ProcedureOutput out;
        out.procedure_id = "HEATMAP";
        out.title = p.title;
        out.scalars["rows"] = static_cast<double>(n);
        out.scalars["cols"] = static_cast<double>(k);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Heat map displaying " + std::to_string(n) + " x " + std::to_string(k) + " matrix.";
        return out;
    }
};

// ============================================================================
// 20. SURFACEPLOT — Surface and Contour Plots
// ============================================================================
class SurfacePlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SURFACEPLOT", "Surface and Contour Plots", "Plot/Surface Plots/Surface and Contour Plots", "Plot",
                         "Generates interpolated 3D surface and 2D contour grids from scattered (X, Y, Z) points.",
                         {"surface", "contour", "3d"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, true, "X coordinate", {}},
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Y coordinate", {}},
            {"Z", "Z Variable", InputKind::NumericColumn, true, "Response surface value", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"grid_size", "Grid Resolution", OptionKind::Int, 20, 5, 60, true, {}, "Grid points per axis"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Surface Summary", OutputKind::Table, true, {}},
            {"surface", "Surface Plot", OutputKind::Plot, true, {}},
            {"contour", "Contour Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y"}), pick_input(req, {"Z", "Data"})});
        if (!mn) return mn.error();
        const std::size_t g = static_cast<std::size_t>(std::clamp(req.option_int("grid_size", 20), 5, 60));
        auto grid = compute_ordinary_kriging(mn->cols[0], mn->cols[1], mn->cols[2], g, g, -1.0, -1.0, -1.0, &job);
        if (!grid) return grid.error();

        ProcedureOutput out;
        out.procedure_id = "SURFACEPLOT";
        out.title = "Surface and Contour Plots: " + mn->names[2];
        out.scalars["n"] = static_cast<double>(mn->row_indices.size());
        out.scalars["grid_size"] = static_cast<double>(g);

        double zmin = std::numeric_limits<double>::infinity();
        double zmax = -std::numeric_limits<double>::infinity();
        for (const auto& row : grid->z_hat) {
            for (double v : row) {
                zmin = std::min(zmin, v);
                zmax = std::max(zmax, v);
            }
        }
        out.scalars["z_hat_min"] = zmin;
        out.scalars["z_hat_max"] = zmax;

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Interpolated Surface Summary";
        tbl.headers = {"Metric", "Value"};
        tbl.rows = {
            {"Input Points", static_cast<std::int64_t>(mn->row_indices.size())},
            {"Points Used per Grid Node", static_cast<std::int64_t>(grid->neighbours)},
            {"Grid Size", static_cast<std::int64_t>(g)},
            {"Predicted Min", zmin}, {"Predicted Max", zmax},
            {"Variogram Source", grid->fitted ? "Fitted (weighted least squares)" : "Default values (not fitted)"},
            {"Variogram Nugget", grid->nugget}, {"Variogram Sill", grid->sill},
            {"Variogram Range", grid->range}
        };
        out.tables.push_back(std::move(tbl));

        PlotSpec sp;
        sp.key = "surface";
        sp.title = "3D Surface: " + mn->names[2];
        sp.kind = PlotKind::Surface3D;
        sp.x_label = mn->names[0];
        sp.y_label = mn->names[1];
        sp.z_label = mn->names[2];
        sp.matrix = grid->z_hat;
        for (double v : grid->gx) sp.col_labels.push_back(fmt_num(v, 4));
        for (double v : grid->gy) sp.row_labels.push_back(fmt_num(v, 4));

        PlotSpec cp = sp;
        cp.key = "contour";
        cp.title = "Contour Plot: " + mn->names[2];
        cp.kind = PlotKind::Contour;

        out.plots.push_back(std::move(sp));
        out.plots.push_back(std::move(cp));
        out.analysis_summary = "Surface and contour interpolation over " + std::to_string(g) + "x" + std::to_string(g) + " grid by ordinary kriging.";
        return out;
    }
};

// ============================================================================
// 21. CUBICSPLINE — Cubic Spline Interpolation
// ============================================================================
class CubicSplineProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("CUBICSPLINE", "Cubic Spline", "Plot/Scatterplots/Cubic Spline", "Plot",
                         "Natural cubic spline interpolation curve and knot coefficients through (X, Y) data.",
                         {"spline", "interpolation", "smooth"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, true, "Knot X coordinates", {}},
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Knot Y values", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"eval_points", "Evaluation Points", OptionKind::Int, 100, 10, 500, true, {}, "Curve density"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coeffs", "Spline Coefficients", OutputKind::Table, true, {}},
            {"plot", "Cubic Spline Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y", "Data"})});
        if (!mn) return mn.error();
        auto sp = fit_natural_cubic_spline(mn->cols[0], mn->cols[1]);
        if (!sp) return sp.error();

        const int m = std::clamp(req.option_int("eval_points", 100), 10, 500);
        ProcedureOutput out;
        out.procedure_id = "CUBICSPLINE";
        out.title = "Cubic Spline: " + mn->names[1] + " vs " + mn->names[0];
        out.scalars["n_knots"] = static_cast<double>(sp->x.size());

        TableOutput tbl;
        tbl.key = "coeffs";
        tbl.title = "Natural Cubic Spline Segment Coefficients";
        tbl.headers = {"Interval", "X_i", "a (const)", "b (linear)", "c (quad)", "d (cubic)"};
        for (std::size_t i = 0; i + 1 < sp->x.size(); ++i) {
            tbl.rows.push_back({static_cast<std::int64_t>(i + 1), sp->x[i],
                                sp->a[i], sp->b[i], sp->c[i], sp->d[i]});
        }
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.kind = PlotKind::Scatter;
        p.x_label = mn->names[0];
        p.y_label = mn->names[1];

        PlotSeries knots;
        knots.name = "Data Knots";
        knots.kind = PlotKind::Scatter;
        knots.x = sp->x;
        knots.y = sp->a;
        knots.color = palette_color(0);

        PlotSeries curve;
        curve.name = "Cubic Spline";
        curve.kind = PlotKind::Line;
        curve.show_markers = false;
        curve.show_line = true;
        curve.color = "#DC2626";
        const double xmin = sp->x.front();
        const double xmax = sp->x.back();
        for (int i = 0; i < m; ++i) {
            const double xq = xmin + (xmax - xmin) * static_cast<double>(i) / static_cast<double>(m - 1);
            curve.x.push_back(xq);
            curve.y.push_back(sp->eval(xq));
        }
        p.series.push_back(std::move(knots));
        p.series.push_back(std::move(curve));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Natural cubic spline fitted through " + std::to_string(sp->x.size()) + " distinct knots.";
        return out;
    }
};

// ============================================================================
// 22. BASELINEPLOT — Time Series Baseline Plot
// ============================================================================
class BaselinePlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("BASELINEPLOT", "Time Series Baseline Plot", "Plot/Time Sequence/Baseline Plot", "Plot",
                         "Plots a time series showing positive and negative deviations from a reference baseline.",
                         {"baseline", "timeseries", "deviation"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data", InputKind::NumericColumn, true, "Time series values", {}},
            {"Time", "Time Index", InputKind::NumericColumn, false, "Optional time column", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"use_custom_baseline", "Use Custom Baseline", OptionKind::Bool, false, 0, 0, false, {}, "If false, uses sample mean"},
            {"baseline", "Baseline Value", OptionKind::Double, 0.0, 0, 0, false, {}, "Reference baseline"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Baseline Summary", OutputKind::Table, true, {}},
            {"plot", "Baseline Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto data_name = pick_input(req, {"Data", "Y"});
        if (data_name.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Specify a data column.");
        auto sx = get_series_with_x(db, req, {data_name}, pick_input(req, {"Time", "X"}));
        if (!sx) return sx.error();
        const auto& yv = sx->mn.cols[0];
        const std::string& yname = sx->mn.names[0];
        const auto s = st::math::compute_summary_stats(yv);
        const double base = req.option_bool("use_custom_baseline", false) ? req.option_double("baseline", 0.0) : s.mean;

        std::int64_t n_above = 0, n_below = 0;
        double sum_pos = 0.0, sum_neg = 0.0;
        for (double v : yv) {
            if (v >= base) { ++n_above; sum_pos += (v - base); }
            else { ++n_below; sum_neg += (base - v); }
        }

        ProcedureOutput out;
        out.procedure_id = "BASELINEPLOT";
        note_dropped(out, sx->mn.dropped_rows);
        out.title = "Baseline Plot: " + yname;
        out.scalars["baseline"] = base;
        out.scalars["n_above"] = static_cast<double>(n_above);
        out.scalars["n_below"] = static_cast<double>(n_below);

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Baseline Deviation Summary";
        tbl.headers = {"Metric", "Value"};
        tbl.rows = {
            {"Baseline", base}, {"Count >= Baseline", n_above}, {"Count < Baseline", n_below},
            {"Sum Above", sum_pos}, {"Sum Below", sum_neg}, {"Net Deviation", sum_pos - sum_neg}
        };
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.kind = PlotKind::Line;
        p.x_label = sx->x_name;
        p.y_label = yname;
        PlotSeries ser;
        ser.name = yname;
        ser.kind = PlotKind::Line;
        ser.show_line = true;
        ser.x = sx->x;
        ser.y = yv;
        ser.color = palette_color(0);
        p.series.push_back(std::move(ser));
        p.ref_lines.push_back({true, base, "Baseline (" + fmt_num(base, 4) + ")", "#DC2626", "dash"});
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Baseline plot for " + yname + " relative to " + fmt_num(base, 4) + ".";
        return out;
    }
};

// ============================================================================
// 23. COMPONENTLINE — Component Line Chart
// ============================================================================
class ComponentLineProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("COMPONENTLINE", "Component Line Chart", "Plot/Business Charts/Component Line Chart", "Plot",
                         "Stacked cumulative line chart displaying components summing to a total over index/time.",
                         {"component", "stacked", "line"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Component Columns", InputKind::NumericColumnList, true, "Two or more component columns", {}},
            {"X", "X / Time", InputKind::NumericColumn, false, "Optional time/index column", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Component Totals", OutputKind::Table, true, {}},
            {"plot", "Component Line Chart", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto sx = get_series_with_x(db, req, pick_input_list(req, {"Data", "Columns"}), pick_input(req, {"X", "Time"}));
        if (!sx) return sx.error();
        const MultiNum* mn = &sx->mn;
        const std::size_t n = mn->row_indices.size();
        const std::size_t k = mn->cols.size();
        PlotSpec p;
        p.key = "plot";
        p.title = "Component Line Chart";
        p.kind = PlotKind::Line;
        p.x_label = sx->x_name;
        p.y_label = "Cumulative Value";

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Component Shares";
        tbl.headers = {"Component", "Sum", "Share (%)", "Mean"};

        std::vector<double> cum(n, 0.0);
        double grand = 0.0;
        std::vector<double> col_sums(k, 0.0);
        for (std::size_t j = 0; j < k; ++j) {
            for (double v : mn->cols[j]) col_sums[j] += v;
            grand += col_sums[j];
        }
        for (std::size_t j = 0; j < k; ++j) {
            const double share = grand != 0.0 ? 100.0 * col_sums[j] / grand : kNaN;
            tbl.rows.push_back({mn->names[j], col_sums[j], share, col_sums[j] / static_cast<double>(n)});
            for (std::size_t i = 0; i < n; ++i) cum[i] += mn->cols[j][i];
            PlotSeries s;
            s.name = mn->names[j] + " (cum)";
            s.kind = PlotKind::Line;
            s.show_line = true;
            s.x = sx->x;
            s.y = cum;
            s.color = palette_color(j);
            p.series.push_back(std::move(s));
        }

        ProcedureOutput out;
        out.procedure_id = "COMPONENTLINE";
        out.title = "Component Line Chart";
        out.scalars["grand_total"] = grand;
        out.scalars["n_components"] = static_cast<double>(k);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Component line chart with " + std::to_string(k) + " cumulative series (grand total = " + fmt_num(grand, 5) + ").";
        return out;
    }
};

// ============================================================================
// 24. HIGHLOWCLOSE — High-Low-Close Plot
// ============================================================================
class HighLowCloseProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("HIGHLOWCLOSE", "High-Low-Close Plot", "Plot/Time Sequence/High-Low-Close Plot", "Plot",
                         "Financial high-low-close (and optional open) candlestick plot.",
                         {"hlc", "ohlc", "stock"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"High", "High", InputKind::NumericColumn, true, "Period high", {}},
            {"Low", "Low", InputKind::NumericColumn, true, "Period low", {}},
            {"Close", "Close", InputKind::NumericColumn, true, "Period close", {}},
            {"Open", "Open", InputKind::NumericColumn, false, "Optional period open", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Summary", OutputKind::Table, true, {}},
            {"plot", "High-Low-Close Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto hname = pick_input(req, {"High"});
        const auto lname = pick_input(req, {"Low"});
        const auto cname = pick_input(req, {"Close"});
        const auto oname = pick_input(req, {"Open"});
        std::vector<std::string> cols = {hname, lname, cname};
        if (!oname.empty()) cols.push_back(oname);
        auto mn = get_multi_numeric(db, req, cols);
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid HLC rows.");

        std::size_t outside = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double hi = mn->cols[0][i], lo = mn->cols[1][i];
            if (hi < lo) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "High is below Low in row " + std::to_string(mn->row_indices[i] + 1) + ".");
            }
            for (std::size_t j = 2; j < mn->cols.size(); ++j) {
                if (mn->cols[j][i] > hi || mn->cols[j][i] < lo) {
                    ++outside;
                    break;
                }
            }
        }
        const auto sc = st::math::compute_summary_stats(mn->cols[2]);
        double max_h = mn->cols[0][0], min_l = mn->cols[1][0];
        for (std::size_t i = 0; i < n; ++i) {
            max_h = std::max(max_h, mn->cols[0][i]);
            min_l = std::min(min_l, mn->cols[1][i]);
        }

        ProcedureOutput out;
        out.procedure_id = "HIGHLOWCLOSE";
        out.title = "High-Low-Close Plot";
        if (outside > 0) out.warnings.push_back(std::to_string(outside) + " period(s) have an open or close outside the high-low range.");
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["high_max"] = max_h;
        out.scalars["low_min"] = min_l;
        out.scalars["close_mean"] = sc.mean;

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Price Range Summary";
        tbl.headers = {"Metric", "Value"};
        tbl.rows = {
            {"Periods", static_cast<std::int64_t>(n)},
            {"Highest High", max_h}, {"Lowest Low", min_l},
            {"Close Mean", sc.mean}, {"Close Std. Dev.", sc.stddev},
            {"First Close", mn->cols[2].front()}, {"Last Close", mn->cols[2].back()}
        };
        out.tables.push_back(std::move(tbl));

        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.kind = PlotKind::Candlestick;
        p.x_label = "Period";
        p.y_label = "Price";
        PlotSeries s;
        s.name = "HLC";
        s.kind = PlotKind::Candlestick;
        for (std::size_t i = 0; i < n; ++i) s.x.push_back(static_cast<double>(i + 1));
        s.upper = mn->cols[0];
        s.lower = mn->cols[1];
        s.y = mn->cols[2];
        if (mn->cols.size() >= 4) s.extra = mn->cols[3];
        p.series.push_back(std::move(s));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "High-Low-Close plot across " + std::to_string(n) + " periods.";
        return out;
    }
};

// ============================================================================
// 25. WATERFALL_SEQ & 26. WATERFALL_ORD — Waterfall Plots
// ============================================================================
class WaterfallProc final : public IProcedure {
public:
    explicit WaterfallProc(bool ordered) : ordered_(ordered) {}
    ProcedureMetadata metadata() const override {
        if (ordered_) {
            return make_meta("WATERFALL_ORD", "Ordered Waterfall Plot", "Plot/Business Charts/Ordered Waterfall Plot", "Plot",
                             "Bridge waterfall chart with delta steps sorted by magnitude.",
                             {"waterfall", "bridge", "ordered"});
        }
        return make_meta("WATERFALL_SEQ", "Sequential Waterfall Plot", "Plot/Business Charts/Sequential Waterfall Plot", "Plot",
                         "Bridge waterfall chart accumulating positive and negative changes sequentially.",
                         {"waterfall", "bridge", "sequential"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Change Values", InputKind::NumericColumn, true, "Incremental deltas", {}},
            {"Labels", "Step Labels", InputKind::AnyColumn, false, "Optional step labels", {}}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Waterfall Bridge", OutputKind::Table, true, {}},
            {"plot", ordered_ ? "Ordered Waterfall Plot" : "Sequential Waterfall Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto col = get_numeric_col(db, req, pick_input(req, {"Data", "Values", "Delta"}));
        if (!col) return col.error();
        if (col->values.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No data.");

        const auto lc_r = resolve_optional(db, req, {"Labels", "Category"});
        if (!lc_r) return lc_r.error();
        const st::model::Column* lc = *lc_r;

        std::vector<std::pair<std::string, double>> items;
        for (std::size_t i = 0; i < col->values.size(); ++i) {
            items.emplace_back(lc ? lc->as_string(col->row_indices[i]) : ("Step " + std::to_string(i + 1)), col->values[i]);
        }
        if (ordered_) {
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return std::abs(a.second) > std::abs(b.second); });
        }

        ProcedureOutput out;
        out.procedure_id = ordered_ ? "WATERFALL_ORD" : "WATERFALL_SEQ";
        out.title = ordered_ ? "Ordered Waterfall Plot" : "Sequential Waterfall Plot";

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Cumulative Bridge Table";
        tbl.headers = {"Step", "Delta", "Start", "End"};

        PlotSpec p;
        p.key = "plot";
        p.title = out.title;
        p.kind = PlotKind::Waterfall;
        p.x_label = "Step";
        p.y_label = "Value";
        PlotSeries s;
        s.name = "Bridge";
        s.kind = PlotKind::Waterfall;

        double running = 0.0;
        for (std::size_t i = 0; i < items.size(); ++i) {
            const double start = running;
            running += items[i].second;
            tbl.rows.push_back({items[i].first, items[i].second, start, running});
            s.x.push_back(static_cast<double>(i + 1));
            s.lower.push_back(std::min(start, running));
            s.upper.push_back(std::max(start, running));
            s.y.push_back(items[i].second);
            s.labels.push_back(items[i].first);
        }
        out.scalars["total"] = running;
        p.series.push_back(std::move(s));
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = out.title + " ending at cumulative total " + fmt_num(running, 5) + ".";
        return out;
    }
private:
    bool ordered_;
};

// ============================================================================
// 27. WATERFALL_3D — Three-Dimensional Waterfall Plot
// ============================================================================
class Waterfall3dProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("WATERFALL_3D", "Three-Dimensional Waterfall Plot", "Plot/Surface Plots/Three-Dimensional Waterfall", "Plot",
                         "3D ribbon/waterfall plot displaying multiple aligned numeric profiles.",
                         {"waterfall", "3d", "ribbon"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Profile Columns", InputKind::NumericColumnList, true, "Two or more profile columns", {}}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Profile Summary", OutputKind::Table, true, {}},
            {"plot", "3D Waterfall Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, pick_input_list(req, {"Data", "Columns"}));
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        const std::size_t k = mn->cols.size();
        if (n == 0 || k == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No data.");

        PlotSpec p;
        p.key = "plot";
        p.title = "3D Waterfall Plot";
        p.kind = PlotKind::Surface3D;
        p.col_labels = mn->names;
        p.matrix.assign(n, std::vector<double>(k, 0.0));
        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Profile Summary";
        tbl.headers = {"Profile", "Min", "Mean", "Max"};
        for (std::size_t j = 0; j < k; ++j) {
            const auto s = st::math::compute_summary_stats(mn->cols[j]);
            tbl.rows.push_back({mn->names[j], s.minimum, s.mean, s.maximum});
            for (std::size_t i = 0; i < n; ++i) p.matrix[i][j] = mn->cols[j][i];
        }
        for (std::size_t i = 0; i < n; ++i) p.row_labels.push_back(std::to_string(i + 1));

        ProcedureOutput out;
        out.procedure_id = "WATERFALL_3D";
        out.title = "3D Waterfall Plot";
        out.scalars["profiles"] = static_cast<double>(k);
        out.scalars["points"] = static_cast<double>(n);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "3D waterfall plot of " + std::to_string(k) + " profiles (" + std::to_string(n) + " points each).";
        return out;
    }
};

// ============================================================================
// 28. TORNADOPLOT — Tornado and Butterfly Plots
// ============================================================================
class TornadoPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("TORNADOPLOT", "Tornado and Butterfly Plots", "Plot/Business Charts/Tornado and Butterfly Plots", "Plot",
                         "Diverging bars comparing two non-negative samples (counts or percentages) across categories.",
                         {"tornado", "butterfly", "sensitivity"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Left", "Left Series", InputKind::NumericColumn, true, "Left/low value", {}},
            {"Right", "Right Series", InputKind::NumericColumn, true, "Right/high value", {}},
            {"Labels", "Category Labels", InputKind::AnyColumn, false, "Optional label column", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"sort", "Sort Bars by Total", OptionKind::Bool, true, 0, 0, false, {}, "Largest sum of both samples first"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Tornado Table", OutputKind::Table, true, {}},
            {"plot", "Tornado Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"Left", "Low"}), pick_input(req, {"Right", "High"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n == 0) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No data.");

        const auto lc_r = resolve_optional(db, req, {"Labels", "Category"});
        if (!lc_r) return lc_r.error();
        const st::model::Column* lc = *lc_r;
        struct Item { std::string label; double left; double right; double total; };
        std::vector<Item> items;
        for (std::size_t i = 0; i < n; ++i) {
            const double l = mn->cols[0][i];
            const double r = mn->cols[1][i];
            if (l < 0.0 || r < 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Tornado plots need non-negative values (row " + std::to_string(mn->row_indices[i] + 1) + ").");
            }
            items.push_back({lc ? lc->as_string(mn->row_indices[i]) : ("Item " + std::to_string(i + 1)),
                             l, r, l + r});
        }
        if (req.option_bool("sort", true)) {
            std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.total > b.total; });
        }

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Tornado Plot Data";
        tbl.headers = {"Category", mn->names[0], mn->names[1], "Total"};
        PlotSpec p;
        p.key = "plot";
        p.title = "Tornado Plot";
        p.kind = PlotKind::Bar;
        p.x_label = "Value";
        p.y_label = "Category";
        PlotSeries s_left, s_right;
        s_left.name = mn->names[0];
        s_left.kind = PlotKind::Bar;
        s_left.color = "#DC2626";
        s_right.name = mn->names[1];
        s_right.kind = PlotKind::Bar;
        s_right.color = "#2563EB";
        for (std::size_t i = 0; i < items.size(); ++i) {
            tbl.rows.push_back({items[i].label, items[i].left, items[i].right, items[i].total});
            const double pos = static_cast<double>(i + 1);
            s_left.x.push_back(pos);
            s_left.y.push_back(-items[i].left);
            s_left.labels.push_back(items[i].label);
            s_right.x.push_back(pos);
            s_right.y.push_back(items[i].right);
            s_right.labels.push_back(items[i].label);
        }
        p.series.push_back(std::move(s_left));
        p.series.push_back(std::move(s_right));
        stack_from_zero(p.series);
        p.ref_lines.push_back({true, 0.0, "0", "#334155", "solid"});

        ProcedureOutput out;
        out.procedure_id = "TORNADOPLOT";
        out.title = "Tornado Plot";
        double top = 0.0;
        std::string top_label;
        for (const auto& it : items) {
            if (top_label.empty() || it.total > top) {
                top = it.total;
                top_label = it.label;
            }
        }
        out.scalars["max_total"] = top;
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Tornado plot of " + std::to_string(items.size()) + " categories; largest total: '" + top_label +
                               "' (" + fmt_num(top, 4) + ").";
        return out;
    }
};

// ============================================================================
// 29. LIKERT — Likert Plot
// ============================================================================
class LikertProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("LIKERT", "Likert Plot", "Plot/Business Charts/Likert Plot", "Plot",
                         "Diverging stacked percentage chart for ordered Likert survey responses.",
                         {"likert", "survey", "ordinal"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Columns", InputKind::AnyColumnList, true,
             "Count columns, one per scale level in order; or columns of raw responses, one per question", {}},
            {"Categories", "Categories", InputKind::AnyColumn, false, "Row labels (count data)", {}},
            {"NoResponse", "No Response", InputKind::NumericColumn, false, "Number of non-responses (count data)", {}},
            {"Grouping", "Grouping", InputKind::AnyColumn, false, "Optional group of each category (count data)", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"layout", "Data Layout", OptionKind::Enum, "auto", 0, 0, false, {"auto", "counts", "responses"},
             "auto: three or more numeric columns are counts, anything else is raw responses"},
            {"levels", "Level Order", OptionKind::String, "", 0, 0, false, {},
             "Raw responses only: scale levels from lowest to highest, separated by semicolons"},
            {"from", "Value of First Level", OptionKind::Double, 1.0, 0, 0, false, {}, "Used for mean, median and SD"},
            {"by", "Increment Between Levels", OptionKind::Double, 1.0, 0, 0, false, {}, "May be negative"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Response Breakdown (%)", OutputKind::Table, true, {}},
            {"stats", "Summary Statistics", OutputKind::Table, true, {}},
            {"plot", "Likert Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto names = pick_input_list(req, {"Data", "Columns", "Items"});
        if (names.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Specify at least one Likert column.");
        bool all_numeric = true;
        for (const auto& name : names) {
            const auto* c = db.resolve_column(name);
            if (!c) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + name);
            all_numeric = all_numeric && c->type == st::model::ColumnType::Numeric;
        }
        const std::string layout = to_lower_ascii(req.option_str("layout", "auto"));
        if (layout != "auto" && layout != "counts" && layout != "responses") {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Unknown data layout: " + layout);
        }
        const bool counts = layout == "counts" || (layout == "auto" && all_numeric && names.size() >= 3);
        const double from = req.option_double("from", 1.0);
        const double by = req.option_double("by", 1.0);
        if (!std::isfinite(from) || !std::isfinite(by) || by == 0.0) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "The increment between levels must not be 0.");
        }

        ProcedureOutput out;
        out.procedure_id = "LIKERT";
        out.title = "Likert Plot";
        std::vector<std::string> levels;
        std::vector<Row> rows;
        bool has_nr = false;
        if (counts) {
            if (auto e = read_counts(db, req, names, levels, rows, has_nr, out.warnings)) return *e;
        } else {
            if (auto e = read_responses(db, req, names, levels, rows, out.warnings)) return *e;
        }
        if (rows.empty()) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No responses to plot.");

        const std::size_t k = levels.size();
        TableOutput tbl, stats;
        tbl.key = "table";
        tbl.title = "Likert Percentage Distribution";
        tbl.headers = {"Item", "Total Count"};
        for (const auto& lv : levels) tbl.headers.push_back(lv + " (%)");
        if (has_nr) tbl.headers.push_back("No Response (%)");
        stats.key = "stats";
        stats.title = "Summary Statistics";
        stats.headers = {"Item", "Count", "Mean", "Median", "Mode", "Std. Deviation"};
        stats.footnotes = {"No responses are excluded. The standard deviation divides by the count."};

        PlotSpec p;
        p.key = "plot";
        p.title = "Likert Plot";
        p.kind = PlotKind::Bar;
        p.x_label = "Item";
        p.y_label = "Percentage (scale centre at 0)";
        p.ref_lines.push_back({true, 0.0, "0", "#334155", "solid"});
        for (std::size_t l = 0; l < k; ++l) {
            PlotSeries s;
            s.name = levels[l];
            s.kind = PlotKind::Bar;
            s.color = palette_color(l);
            p.series.push_back(std::move(s));
        }

        for (std::size_t i = 0; i < rows.size(); ++i) {
            const Row& r = rows[i];
            double answered = 0.0;
            for (double c : r.counts) answered += c;
            const double total = answered + r.no_response;
            std::vector<CellValue> cells = {r.label, total};
            std::vector<double> pct(k, 0.0);
            for (std::size_t l = 0; l < k; ++l) {
                pct[l] = 100.0 * r.counts[l] / total;
                cells.push_back(pct[l]);
            }
            if (has_nr) cells.push_back(100.0 * r.no_response / total);
            tbl.rows.push_back(std::move(cells));

            // The middle of the scale sits at 0: levels below it extend left, a middle level straddles 0.
            double edge = 0.0;
            for (std::size_t l = 0; l < k / 2; ++l) edge -= pct[l];
            if (k % 2 == 1) edge -= 0.5 * pct[k / 2];
            for (std::size_t l = 0; l < k; ++l) {
                auto& s = p.series[l];
                s.x.push_back(static_cast<double>(i + 1));
                s.y.push_back(pct[l]);
                s.lower.push_back(edge);
                edge += pct[l];
                s.upper.push_back(edge);
                s.labels.push_back(r.label);
            }
            add_stats(stats, r, answered, from, by);
        }
        for (auto& s : p.series) s.stacked = true;

        out.scalars["n_items"] = static_cast<double>(rows.size());
        out.scalars["n_levels"] = static_cast<double>(k);
        out.tables.push_back(std::move(tbl));
        out.tables.push_back(std::move(stats));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Likert chart of " + std::to_string(rows.size()) + " item(s) across " + std::to_string(k) +
                               " levels, read as " + (counts ? "counts per level." : "raw responses.");
        return out;
    }

private:
    struct Row {
        std::string label;
        std::vector<double> counts;
        double no_response{0.0};
    };

    static void add_stats(TableOutput& t, const Row& r, double answered, double from, double by) {
        if (answered <= 0.0) {
            t.rows.push_back({r.label, 0.0, kNaN, kNaN, kNaN, kNaN});
            return;
        }
        auto value = [&](std::size_t l) { return from + by * static_cast<double>(l); };
        double mean = 0.0, ss = 0.0;
        std::size_t mode = 0;
        for (std::size_t l = 0; l < r.counts.size(); ++l) {
            mean += value(l) * r.counts[l] / answered;
            if (r.counts[l] > r.counts[mode]) mode = l;
        }
        for (std::size_t l = 0; l < r.counts.size(); ++l) ss += r.counts[l] * (value(l) - mean) * (value(l) - mean);
        // Median: average of the two middle responses when the split falls exactly between two levels.
        double median = value(r.counts.size() - 1), cum = 0.0;
        for (std::size_t l = 0; l < r.counts.size(); ++l) {
            cum += r.counts[l];
            if (cum > 0.5 * answered) {
                median = value(l);
                break;
            }
            if (cum == 0.5 * answered) {
                std::size_t next = l + 1;
                while (next < r.counts.size() && r.counts[next] == 0.0) ++next;
                median = 0.5 * (value(l) + value(std::min(next, r.counts.size() - 1)));
                break;
            }
        }
        t.rows.push_back({r.label, answered, mean, median, value(mode), std::sqrt(ss / answered)});
    }

    using MaybeError = std::optional<st::core::Error>;

    static MaybeError read_counts(const st::model::DataBook& db, const ProcedureRequest& req,
                                  const std::vector<std::string>& names, std::vector<std::string>& levels,
                                  std::vector<Row>& rows, bool& has_nr, std::vector<std::string>& warnings) {
        auto all = names;
        const auto nr = pick_input(req, {"NoResponse"});
        has_nr = !nr.empty();
        if (has_nr) all.push_back(nr);
        auto mn = get_multi_numeric(db, req, all);
        if (!mn) return mn.error();
        const auto lc = resolve_optional(db, req, {"Categories", "Labels"});
        if (!lc) return lc.error();
        const auto gc = resolve_optional(db, req, {"Grouping"});
        if (!gc) return gc.error();
        levels.assign(mn->names.begin(), mn->names.begin() + static_cast<std::ptrdiff_t>(names.size()));
        if (mn->dropped_rows > 0) warnings.push_back(std::to_string(mn->dropped_rows) + " row(s) with missing counts ignored.");
        for (std::size_t i = 0; i < mn->row_indices.size(); ++i) {
            const std::size_t r = mn->row_indices[i];
            Row row;
            row.label = *lc ? (*lc)->as_string(r) : "Row " + std::to_string(r + 1);
            if (*gc) row.label = (*gc)->as_string(r) + ": " + row.label;
            double total = 0.0;
            for (std::size_t j = 0; j < all.size(); ++j) {
                const double v = mn->cols[j][i];
                if (v < 0.0) {
                    return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                                "Negative count in '" + mn->names[j] + "' (row " + std::to_string(r + 1) + ").");
                }
                total += v;
                if (j < names.size()) row.counts.push_back(v);
                else row.no_response = v;
            }
            if (total > 0.0) rows.push_back(std::move(row));
            else warnings.push_back("'" + row.label + "' has no responses and is not shown.");
        }
        return std::nullopt;
    }

    static MaybeError read_responses(const st::model::DataBook& db, const ProcedureRequest& req,
                                     const std::vector<std::string>& names, std::vector<std::string>& levels,
                                     std::vector<Row>& rows, std::vector<std::string>& warnings) {
        std::vector<CatCol> cols;
        std::vector<std::string> seen;
        for (const auto& name : names) {
            auto c = get_category_col(db, req, name);
            if (!c) return c.error();
            for (const auto& v : c->values) {
                if (std::find(seen.begin(), seen.end(), v) == seen.end()) seen.push_back(v);
            }
            cols.push_back(std::move(*c));
        }
        std::istringstream in(req.option_str("levels", ""));
        for (std::string lv; std::getline(in, lv, ';');) {
            const auto b = lv.find_first_not_of(" \t");
            if (b != std::string::npos) levels.push_back(lv.substr(b, lv.find_last_not_of(" \t") - b + 1));
        }
        if (levels.empty()) levels = order_levels(seen, warnings);
        for (const auto& v : seen) {
            if (std::find(levels.begin(), levels.end(), v) == levels.end()) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Response '" + v + "' is not in the 'levels' option.");
            }
        }
        for (const auto& c : cols) {
            if (c.values.empty()) {
                warnings.push_back("'" + c.name + "' has no responses and is not shown.");
                continue;
            }
            Row row;
            row.label = c.name;
            row.counts.assign(levels.size(), 0.0);
            for (const auto& v : c.values) {
                row.counts[static_cast<std::size_t>(std::find(levels.begin(), levels.end(), v) - levels.begin())] += 1.0;
            }
            rows.push_back(std::move(row));
        }
        return std::nullopt;
    }

    // Numbers in numeric order, common agreement scales in their usual order, otherwise order of appearance.
    static std::vector<std::string> order_levels(std::vector<std::string> seen, std::vector<std::string>& warnings) {
        auto as_number = [](const std::string& s) {
            char* end = nullptr;
            const double v = std::strtod(s.c_str(), &end);
            return end != s.c_str() && *end == '\0' ? v : kNaN;
        };
        if (std::all_of(seen.begin(), seen.end(), [&](const auto& s) { return std::isfinite(as_number(s)); })) {
            std::sort(seen.begin(), seen.end(), [&](const auto& a, const auto& b) { return as_number(a) < as_number(b); });
            return seen;
        }
        static const std::map<std::string, int> kRank = {
            {"strongly disagree", 1}, {"disagree", 2}, {"somewhat disagree", 3}, {"slightly disagree", 3},
            {"neutral", 4}, {"no opinion", 4}, {"undecided", 4}, {"neither agree nor disagree", 4},
            {"somewhat agree", 5}, {"slightly agree", 5}, {"agree", 6}, {"strongly agree", 7}
        };
        auto rank = [&](const std::string& s) {
            const auto it = kRank.find(to_lower_ascii(s));
            return it == kRank.end() ? 0 : it->second;
        };
        if (std::all_of(seen.begin(), seen.end(), [&](const auto& s) { return rank(s) > 0; })) {
            std::stable_sort(seen.begin(), seen.end(), [&](const auto& a, const auto& b) { return rank(a) < rank(b); });
            return seen;
        }
        warnings.push_back("The order of the scale levels is unknown; order of appearance is used. Set 'levels' to fix it.");
        return seen;
    }
};

// ============================================================================
// 30. POPPYRAMID — Population Pyramid
// ============================================================================
class PopPyramidProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("POPPYRAMID", "Population Pyramid", "Plot/Business Charts/Population Pyramid", "Plot",
                         "Back-to-back horizontal histogram comparing two population groups.",
                         {"pyramid", "demographics", "histogram"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Left", "Left Group", InputKind::NumericColumn, true, "First group (e.g., Male)", {}},
            {"Right", "Right Group", InputKind::NumericColumn, true, "Second group (e.g., Female)", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {{"bins", "Number of Bins", OptionKind::Int, 10, 2, 100, true, {}, "Age/value bins"}};
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Pyramid Table", OutputKind::Table, true, {}},
            {"plot", "Population Pyramid", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        auto c1 = get_numeric_col(db, req, pick_input(req, {"Left", "Data1"}));
        auto c2 = get_numeric_col(db, req, pick_input(req, {"Right", "Data2"}));
        if (!c1) return c1.error();
        if (!c2) return c2.error();
        if (c1->values.empty() || c2->values.empty()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Both groups must contain numeric data.");
        }
        const auto nb = bounded_int(req, "bins", 10, 2, 100);
        if (!nb) return nb.error();
        const int nbins = *nb;
        const auto s1 = st::math::compute_summary_stats(c1->values);
        const auto s2 = st::math::compute_summary_stats(c2->values);
        const double gmin = std::min(s1.minimum, s2.minimum);
        const double gmax = std::max(s1.maximum, s2.maximum);
        const double bw = gmax > gmin ? (gmax - gmin) / static_cast<double>(nbins) : 1.0;

        std::vector<std::int64_t> h1(static_cast<std::size_t>(nbins), 0);
        std::vector<std::int64_t> h2(static_cast<std::size_t>(nbins), 0);
        for (double v : c1->values) {
            const int b = std::clamp(static_cast<int>((v - gmin) / bw), 0, nbins - 1);
            ++h1[static_cast<std::size_t>(b)];
        }
        for (double v : c2->values) {
            const int b = std::clamp(static_cast<int>((v - gmin) / bw), 0, nbins - 1);
            ++h2[static_cast<std::size_t>(b)];
        }

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Population Pyramid Bins";
        tbl.headers = {"Lower", "Upper", c1->name, c2->name};
        PlotSpec p;
        p.key = "plot";
        p.title = "Population Pyramid: " + c1->name + " vs " + c2->name;
        p.kind = PlotKind::Bar;
        PlotSeries s_l, s_r;
        s_l.name = c1->name;
        s_l.kind = PlotKind::Bar;
        s_l.color = "#2563EB";
        s_r.name = c2->name;
        s_r.kind = PlotKind::Bar;
        s_r.color = "#DB2777";
        for (int b = 0; b < nbins; ++b) {
            const double lo = gmin + static_cast<double>(b) * bw;
            const double hi = lo + bw;
            tbl.rows.push_back({lo, hi, h1[static_cast<std::size_t>(b)], h2[static_cast<std::size_t>(b)]});
            const double mid = 0.5 * (lo + hi);
            s_l.labels.push_back(fmt_num(lo, 4) + " - " + fmt_num(hi, 4));
            s_r.labels.push_back(s_l.labels.back());
            s_l.x.push_back(mid);
            s_l.y.push_back(-static_cast<double>(h1[static_cast<std::size_t>(b)]));
            s_r.x.push_back(mid);
            s_r.y.push_back(static_cast<double>(h2[static_cast<std::size_t>(b)]));
        }
        p.series.push_back(std::move(s_l));
        p.series.push_back(std::move(s_r));
        stack_from_zero(p.series);
        p.ref_lines.push_back({true, 0.0, "0", "#334155", "solid"});

        ProcedureOutput out;
        out.procedure_id = "POPPYRAMID";
        note_dropped(out, c1->missing_count, c1->name);
        note_dropped(out, c2->missing_count, c2->name);
        out.title = p.title;
        out.scalars["n_left"] = static_cast<double>(c1->values.size());
        out.scalars["n_right"] = static_cast<double>(c2->values.size());
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Population pyramid comparing " + c1->name + " (n=" + std::to_string(c1->values.size()) +
                               ") and " + c2->name + " (n=" + std::to_string(c2->values.size()) + ").";
        return out;
    }
};

// ============================================================================
// 31. SUNFLOWERPLOT — Sunflower Plot
// ============================================================================
class SunflowerPlotProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("SUNFLOWERPLOT", "Sunflower Plot", "Plot/Scatterplots/Sunflower Plot", "Plot",
                         "Counts overplotted (X, Y) points in hexagonal cells and draws each full cell as a sunflower whose petals show the count.",
                         {"sunflower", "overplot", "density"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, true, "X coordinate", {}},
            {"Y", "Y Variable", InputKind::NumericColumn, true, "Y coordinate", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"bins", "Number of Bins per Axis", OptionKind::Int, 50, 4, 200, true, {}, "Hexagons along each axis"},
            {"min_frequency", "Minimum Bin Frequency", OptionKind::Int, 3, 1, 1000000, true, {},
             "Cells with fewer observations show them as single points"},
            {"randomize_angles", "Randomize Angles of Petals", OptionKind::Bool, false, 0, 0, false, {},
             "Start each sunflower at a random angle instead of upright"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Occupied Cells", OutputKind::Table, true, {}},
            {"plot", "Sunflower Plot", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        auto mn = get_multi_numeric(db, req, {pick_input(req, {"X"}), pick_input(req, {"Y", "Data"})});
        if (!mn) return mn.error();
        const std::size_t n = mn->row_indices.size();
        if (n < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >=2 points.");
        const auto nb = bounded_int(req, "bins", 50, 4, 200);
        if (!nb) return nb.error();
        const auto least = bounded_int(req, "min_frequency", 3, 1, 1000000);
        if (!least) return least.error();
        const int bins = *nb;
        const bool random = req.option_bool("randomize_angles", false);
        const auto& xs = mn->cols[0];
        const auto& ys = mn->cols[1];
        const auto axis = [](const std::vector<double>& v) {
            const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
            const double span = 0.5 * *hi - 0.5 * *lo;  // half, so that it cannot overflow
            return std::tuple{*lo, *hi, span > 0.0 ? span : (*lo != 0.0 ? 0.05 * std::abs(*lo) : 0.5)};
        };
        const auto [x_lo, x_hi, x_half] = axis(xs);
        const auto [y_lo, y_hi, y_half] = axis(ys);
        // bins columns and bins rows of upright hexagons; odd rows are shifted by half a cell. In the units (u, v)
        // the centres are (i + (j odd) / 2, j), a cell is 1 wide and 4/3 high, and the data fill the whole grid.
        const double dx = 2.0 * (x_half / (bins - 0.5)), dy = 2.0 * (y_half / (bins - 1.0));

        struct Cell {
            std::int64_t count{0};
            std::vector<std::size_t> points;  // kept while there are fewer than the minimum
        };
        std::map<std::pair<int, int>, Cell> cells;  // (row, column)
        for (std::size_t i = 0; i < n; ++i) {
            if (i % 8192 == 0) job.throw_if_cancelled();
            const double u = 2.0 * ((0.5 * xs[i] - 0.5 * x_lo) / dx), v = 2.0 * ((0.5 * ys[i] - 0.5 * y_lo) / dy);
            std::pair<int, int> best{0, 0};
            double nearest = std::numeric_limits<double>::infinity();
            const int below = std::clamp(static_cast<int>(v), 0, bins - 1);
            for (int j = below; j <= std::min(below + 1, bins - 1); ++j) {
                const double shift = j % 2 ? 0.5 : 0.0;
                const int k = std::clamp(static_cast<int>(std::floor(u - shift + 0.5)), 0, bins - 1);
                const double du = u - shift - k, dv = v - j;
                const double d = du * du + 0.75 * dv * dv;  // a regular hexagon 1 wide has rows sqrt(3)/2 apart
                if (d < nearest) {
                    nearest = d;
                    best = {j, k};
                }
            }
            auto& c = cells[best];
            if (++c.count < *least) c.points.push_back(i);
            else c.points.clear();
        }

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Sunflower Cell Counts";
        tbl.headers = {"Center X", "Center Y", "Count", "Petals", "Observations per Petal"};
        PlotSpec p;
        p.key = "plot";
        p.title = "Sunflower Plot: " + mn->names[1] + " vs " + mn->names[0];
        p.subtitle = "Number of observations: " + std::to_string(n);
        p.kind = PlotKind::Scatter;
        p.x_label = mn->names[0];
        p.y_label = mn->names[1];
        PlotSeries single;
        single.name = "Single observations";
        single.kind = PlotKind::Scatter;
        single.color = kRayColor;
        single.marker_size = 4.0;

        std::array<bool, kFlowers.size()> shown{};
        std::uint64_t state = 0x9E3779B97F4A7C15ULL;  // fixed start: the same data give the same picture
        std::int64_t max_cnt = 0, flowers = 0;
        for (const auto& [at, cell] : cells) {
            const auto [row, col] = at;
            // In two halves: the whole offset can overflow although the centre does not
            const double right = 0.5 * (col + (row % 2 ? 0.5 : 0.0)) * dx, up = 0.5 * row * dy;
            const double cx = (x_lo + right) + right, cy = (y_lo + up) + up;
            max_cnt = std::max(max_cnt, cell.count);
            if (cell.count < *least) {
                tbl.rows.push_back({cx, cy, cell.count, std::monostate{}, std::monostate{}});
                for (const auto i : cell.points) {
                    single.x.push_back(xs[i]);
                    single.y.push_back(ys[i]);
                    single.row_indices.push_back(mn->row_indices[i]);
                }
                continue;
            }
            ++flowers;
            const auto kind = static_cast<std::size_t>(std::find_if(kFlowers.begin(), kFlowers.end(), [&](const auto& f) { return cell.count <= f.most; }) - kFlowers.begin());
            const auto& flower = kFlowers[kind];
            shown[kind] = true;
            const std::int64_t petals = (cell.count + flower.per_petal / 2) / flower.per_petal;
            tbl.rows.push_back({cx, cy, cell.count, petals, flower.per_petal});

            PlotShape s;
            s.name = std::to_string(cell.count) + " observations";
            s.fill = flower.color;
            s.line_color = flower.color;  // closes the seams between neighbours
            s.line_width = 0.5;
            s.ray_color = kRayColor;
            static constexpr double kCorner[6][2] = {{0.0, 2.0 / 3}, {0.5, 1.0 / 3}, {0.5, -1.0 / 3}, {0.0, -2.0 / 3}, {-0.5, -1.0 / 3}, {-0.5, 1.0 / 3}};
            std::vector<double> ring;
            for (const auto& c : kCorner) ring.insert(ring.end(), {cx + c[0] * dx, cy + c[1] * dy});
            s.rings.push_back(std::move(ring));
            double start = 0.0;
            if (random) {
                state = state * 6364136223846793005ULL + 1442695040888963407ULL;
                start = static_cast<double>(state >> 40) / 16777216.0;
            }
            // Beyond this many petals neighbouring rays merge into a solid disc.
            const std::int64_t drawn = std::min<std::int64_t>(petals, 720);
            for (std::int64_t k = 0; k < drawn; ++k) {
                const double a = 2.0 * kPi * (static_cast<double>(k) + start) / static_cast<double>(drawn);  // clockwise from the top
                // The hexagon 1 wide has its sides half a unit from the centre; the rays end just inside.
                const double r = 0.46;
                s.rays.insert(s.rays.end(), {cx, cy, cx + r * std::sin(a) * dx, cy + r * std::cos(a) * dy / std::sqrt(0.75)});
            }
            p.shapes.push_back(std::move(s));
        }
        for (std::size_t k = 0; k < kFlowers.size(); ++k) {
            if (shown[k]) {
                p.legend.push_back({kFlowers[k].per_petal == 1 ? "1 petal = 1 obs." : "1 petal = " + std::to_string(kFlowers[k].per_petal) + " obs.", kFlowers[k].color});
            }
        }
        if (!single.x.empty() || p.shapes.empty()) p.series.push_back(std::move(single));
        p.has_x_bounds = p.has_y_bounds = true;
        p.x_min = std::max(x_lo - dx, std::numeric_limits<double>::lowest());
        p.x_max = std::min(x_hi + dx, std::numeric_limits<double>::max());
        p.y_min = std::max(y_lo - dy, std::numeric_limits<double>::lowest());
        p.y_max = std::min(y_hi + dy, std::numeric_limits<double>::max());

        ProcedureOutput out;
        out.procedure_id = "SUNFLOWERPLOT";
        out.title = p.title;
        note_dropped(out, mn->dropped_rows);
        out.scalars["occupied_cells"] = static_cast<double>(cells.size());
        out.scalars["max_cell_count"] = static_cast<double>(max_cnt);
        out.scalars["sunflowers"] = static_cast<double>(flowers);
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Sunflower plot of " + std::to_string(n) + " points in " + std::to_string(cells.size()) +
                               " occupied cells (max count = " + std::to_string(max_cnt) + "); " + std::to_string(flowers) +
                               " of them hold at least " + std::to_string(*least) + " and are drawn as sunflowers.";
        return out;
    }

private:
    struct Flower {
        std::int64_t most;       // largest count of this kind
        std::int64_t per_petal;  // observations
        const char* color;
    };
    static constexpr std::array<Flower, 4> kFlowers = {{{10, 1, "#FDE047"}, {94, 7, "#4ADE80"}, {658, 49, "#E879F9"},
                                                        {std::numeric_limits<std::int64_t>::max(), 343, "#FB923C"}}};
    static constexpr const char* kRayColor = "#1E3A8A";
};

// ============================================================================
// 32. CUSTOMCHART — Custom Chart Builder
// ============================================================================
class CustomChartProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return make_meta("CUSTOMCHART", "Custom Chart", "Plot/Business Charts/Custom Chart", "Plot",
                         "Flexible chart builder supporting scatter, line, bar and bubble charts.",
                         {"custom", "chart", "builder"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Variable", InputKind::NumericColumn, false, "Optional X column", {}},
            {"Y", "Y Variables", InputKind::NumericColumnList, true, "One or more Y columns", {}},
            {"Size", "Bubble Size", InputKind::NumericColumn, false, "Optional size column", {}}
        };
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"chart_type", "Chart Type", OptionKind::Enum, "scatter", 0, 0, false,
             {"scatter", "line", "bar", "bubble"}, "Plot type"},
            {"title", "Custom Title", OptionKind::String, "Custom Chart", 0, 0, false, {}, "Chart title"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Series Summary", OutputKind::Table, true, {}},
            {"plot", "Custom Chart", OutputKind::Plot, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto y_list = pick_input_list(req, {"Y", "Data", "Columns"});
        auto cols_in = y_list;
        const auto size_name = pick_input(req, {"Size"});
        if (!size_name.empty() && !y_list.empty()) cols_in.push_back(size_name);
        auto sx = get_series_with_x(db, req, cols_in, pick_input(req, {"X"}));
        if (!sx) return sx.error();
        std::vector<double> sizes;
        if (!size_name.empty()) {
            sizes = std::move(sx->mn.cols.back());
            sx->mn.cols.pop_back();
            sx->mn.names.pop_back();
        }
        const MultiNum* mn = &sx->mn;
        const std::size_t n = mn->row_indices.size();

        const std::string ctype = to_lower_ascii(req.option_str("chart_type", "scatter"));
        PlotKind kind = PlotKind::Scatter;
        if (ctype == "line") kind = PlotKind::Line;
        else if (ctype == "bar") kind = PlotKind::Bar;
        else if (ctype == "bubble") kind = PlotKind::Bubble;
        else if (ctype != "scatter") {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Unknown chart type '" + ctype + "'; use scatter, line, bar or bubble.");
        }

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Series Summary";
        tbl.headers = {"Series", "n", "Min", "Mean", "Max", "Std. Dev."};

        PlotSpec p;
        p.key = "plot";
        p.title = req.option_str("title", "Custom Chart");
        p.kind = kind;
        p.x_label = sx->x_name;
        p.y_label = mn->names.size() == 1 ? mn->names[0] : "Value";

        for (std::size_t j = 0; j < mn->cols.size(); ++j) {
            const auto st_s = st::math::compute_summary_stats(mn->cols[j]);
            tbl.rows.push_back({mn->names[j], static_cast<std::int64_t>(st_s.count),
                                st_s.minimum, st_s.mean, st_s.maximum, st_s.stddev});
            PlotSeries ser;
            ser.name = mn->names[j];
            ser.kind = kind;
            ser.x = sx->x;
            ser.y = mn->cols[j];
            ser.show_line = (kind == PlotKind::Line);
            ser.show_markers = (kind != PlotKind::Bar);
            ser.color = palette_color(j);
            for (double sv : sizes) ser.size.push_back(std::max(2.0, sv));
            p.series.push_back(std::move(ser));
        }

        ProcedureOutput out;
        out.procedure_id = "CUSTOMCHART";
        out.title = p.title;
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["n_series"] = static_cast<double>(mn->cols.size());
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(p));
        out.analysis_summary = "Custom " + ctype + " chart with " + std::to_string(mn->cols.size()) + " series.";
        return out;
    }
};

}  // namespace

void register_plots_basic_procedures(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<XyPlotProc>());
    registry.register_procedure(std::make_shared<MxyPlotProc>());
    registry.register_procedure(std::make_shared<MxyzPlotProc>());
    registry.register_procedure(std::make_shared<XPlotProc>());
    registry.register_procedure(std::make_shared<HistogramProc>());
    registry.register_procedure(std::make_shared<MboxPlotProc>());
    registry.register_procedure(std::make_shared<DiamondPlotProc>(false));
    registry.register_procedure(std::make_shared<DiamondPlotProc>(true));
    registry.register_procedure(std::make_shared<DotDiagramProc>(false));
    registry.register_procedure(std::make_shared<DotDiagramProc>(true));
    registry.register_procedure(std::make_shared<ViolinPlotProc>());
    registry.register_procedure(std::make_shared<PieChartProc>());
    registry.register_procedure(std::make_shared<MbarChartProc>());
    registry.register_procedure(std::make_shared<QuantilePlotProc>());
    registry.register_procedure(std::make_shared<ProbPlotProc>(true));
    registry.register_procedure(std::make_shared<ProbPlotProc>(false));
    registry.register_procedure(std::make_shared<ParetoProc>());
    registry.register_procedure(std::make_shared<MatrixPlotProc>());
    registry.register_procedure(std::make_shared<HeatMapProc>());
    registry.register_procedure(std::make_shared<SurfacePlotProc>());
    registry.register_procedure(std::make_shared<CubicSplineProc>());
    registry.register_procedure(std::make_shared<BaselinePlotProc>());
    registry.register_procedure(std::make_shared<ComponentLineProc>());
    registry.register_procedure(std::make_shared<HighLowCloseProc>());
    registry.register_procedure(std::make_shared<WaterfallProc>(false));
    registry.register_procedure(std::make_shared<WaterfallProc>(true));
    registry.register_procedure(std::make_shared<Waterfall3dProc>());
    registry.register_procedure(std::make_shared<TornadoPlotProc>());
    registry.register_procedure(std::make_shared<LikertProc>());
    registry.register_procedure(std::make_shared<PopPyramidProc>());
    registry.register_procedure(std::make_shared<SunflowerPlotProc>());
    registry.register_procedure(std::make_shared<CustomChartProc>());
}

}  // namespace st::proc
